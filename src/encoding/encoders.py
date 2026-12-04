from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class EncodeBatchResult:
    """Batch embeddings and optional audit information."""

    embeddings: np.ndarray
    truncated: Optional[np.ndarray] = None
    token_counts: Optional[np.ndarray] = None


def combine_chunk_sums(
    chunk_sums: np.ndarray,
    chunk_counts: np.ndarray,
    owners: np.ndarray,
    text_count: int,
) -> np.ndarray:
    """Combine chunk sums by valid token counts to obtain the exact mean for each input text."""

    if chunk_sums.ndim != 2:
        raise ValueError("chunk_sums must be a two-dimensional array")
    if chunk_counts.ndim != 1 or owners.ndim != 1:
        raise ValueError("chunk_counts and owners must be one-dimensional arrays")
    if not (len(chunk_sums) == len(chunk_counts) == len(owners)):
        raise ValueError("Chunk statistics have inconsistent row counts")
    if np.any(chunk_counts <= 0):
        raise ValueError("Each chunk must contain at least one valid token")

    totals = np.zeros((text_count, chunk_sums.shape[1]), dtype=np.float32)
    counts = np.zeros(text_count, dtype=np.int64)
    np.add.at(totals, owners, chunk_sums.astype(np.float32, copy=False))
    np.add.at(counts, owners, chunk_counts.astype(np.int64, copy=False))
    if np.any(counts <= 0):
        raise ValueError("At least one text has no valid tokens")
    return totals / counts[:, None].astype(np.float32)


def _is_cuda_oom(error: BaseException) -> bool:
    """Identify CUDA out-of-memory errors without requiring a torch import."""

    name = error.__class__.__name__.lower()
    message = str(error).lower()
    return "outofmemory" in name or "cuda out of memory" in message


def _clear_cuda_cache() -> None:
    """Release Python references and clear the CUDA cache before retrying."""

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        return


def resolve_device(requested: str) -> str:
    """Resolve the auto device; fail when an explicitly requested CUDA device is unavailable."""

    try:
        import torch
    except ImportError as error:
        raise RuntimeError("torch is missing; local models cannot be loaded") from error

    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("%s was requested, but CUDA is unavailable in this environment" % requested)
    return requested


def require_molformer_transformers_compatibility() -> None:
    """Verify that the ONNX interface required by the local MoLFormer configuration is available."""

    import transformers

    try:
        from transformers.onnx import OnnxConfig  # noqa: F401
    except ModuleNotFoundError as error:
        version = getattr(transformers, "__version__", "unknown")
        raise RuntimeError(
            "The local MoLFormer requires transformers.onnx; the current Transformers version is %s. Install transformers==4.40.2 as specified in environment.yml." % version
        ) from error


def choose_model_dtype(device: str) -> Tuple[Any, str]:
    """Prefer BF16 on CUDA and query capabilities on the requested GPU."""

    import torch

    if device.startswith("cuda"):
        parsed_device = torch.device(device)
        device_index = parsed_device.index if parsed_device.index is not None else torch.cuda.current_device()
        supported = False
        if hasattr(torch.cuda, "is_bf16_supported"):
            # Some torch versions do not accept a device argument in is_bf16_supported,
            # so query within the target device context rather than using the current GPU.
            with torch.cuda.device(device_index):
                supported = bool(torch.cuda.is_bf16_supported())
        if supported:
            return torch.bfloat16, "bfloat16"
        return torch.float16, "float16"
    return torch.float32, "float32"


def describe_runtime(
    requested: str,
    model_kind: str = "llama",
) -> Tuple[str, Any, str, dict]:
    """Resolve the device and describe the runtime without binding it to a CUDA ordinal."""

    import torch

    resolved = resolve_device(requested)
    if model_kind == "molformer":
        # MoLFormer initializes linear-attention random features with CPU QR decomposition;
        # geqrf_cpu does not support BF16/FP16, so keep the model in its original FP32 precision.
        model_dtype, dtype_name = torch.float32, "float32"
    else:
        model_dtype, dtype_name = choose_model_dtype(resolved)
    if resolved.startswith("cuda"):
        device = torch.device(resolved)
        index = device.index if device.index is not None else torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(index)
        runtime = {
            "resolved_device": "cuda",
            "gpu_name": str(properties.name),
            "gpu_capability": [int(properties.major), int(properties.minor)],
        }
    else:
        runtime = {
            "resolved_device": resolved.split(":", 1)[0],
            "gpu_name": None,
            "gpu_capability": None,
        }
    return resolved, model_dtype, dtype_name, runtime


def cuda_memory_summary(encoder: Any) -> Optional[str]:
    """Return CUDA memory usage for the current encoder, or None for CPU encoding."""

    torch_module = getattr(encoder, "torch", None)
    device_text = str(getattr(encoder, "device", ""))
    if torch_module is None or not device_text.startswith("cuda") or not torch_module.cuda.is_available():
        return None

    device = torch_module.device(device_text)
    device_index = device.index if device.index is not None else torch_module.cuda.current_device()
    gib = float(1024**3)
    allocated = torch_module.cuda.memory_allocated(device_index) / gib
    reserved = torch_module.cuda.memory_reserved(device_index) / gib
    peak = torch_module.cuda.max_memory_allocated(device_index) / gib
    total = torch_module.cuda.get_device_properties(device_index).total_memory / gib
    return "CUDA memory: allocated %.2f GiB, reserved %.2f GiB, peak %.2f GiB, total %.2f GiB" % (
        allocated,
        reserved,
        peak,
        total,
    )


class LlamaTextEncoder:
    """Encode complete texts with Llama using chunked last-hidden-state mean pooling."""

    kind = "llama"
    dimension = 4096

    def __init__(
        self,
        model_dir: Path,
        device: str = "cuda:0",
        batch_size: int = 16,
        max_tokens: int = 512,
    ) -> None:
        if max_tokens < 2:
            raise ValueError("Llama max_tokens must be at least 2")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as error:
            raise RuntimeError("torch or transformers is missing; Llama cannot be loaded") from error

        self.torch = torch
        (
            self.device,
            self.model_dtype,
            self.model_dtype_name,
            self.runtime_info,
        ) = describe_runtime(device, model_kind="llama")
        self.inference_batch_size = batch_size
        self.max_tokens = max_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir),
            local_files_only=True,
            use_fast=True,
        )
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is None:
                raise ValueError("The Llama tokenizer has neither pad_token_id nor eos_token_id")
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModel.from_pretrained(
            str(model_dir),
            local_files_only=True,
            torch_dtype=self.model_dtype,
            low_cpu_mem_usage=True,
        )
        actual_dimension = int(getattr(self.model.config, "hidden_size", -1))
        if actual_dimension != self.dimension:
            raise ValueError("Llama hidden dimension must be 4096, got %s" % actual_dimension)
        self.model.to(self.device)
        self.model.eval()

    def _text_chunks(self, texts: Sequence[str]) -> Tuple[List[List[int]], List[List[int]], np.ndarray]:
        """Split the complete text at the model token limit and retain special-token masks."""

        input_chunks: List[List[int]] = []
        special_chunks: List[List[int]] = []
        owners: List[int] = []
        special_count = int(self.tokenizer.num_special_tokens_to_add(pair=False))
        content_size = self.max_tokens - special_count
        if content_size < 1:
            raise ValueError("max_tokens is smaller than the tokenizer's required special-token count")

        for owner, text in enumerate(texts):
            content_ids = self.tokenizer.encode(text, add_special_tokens=False)
            if len(content_ids) == 0:
                raise ValueError("Non-missing text has no valid tokens after encoding")
            for start in range(0, len(content_ids), content_size):
                content_chunk = content_ids[start : start + content_size]
                full_ids = self.tokenizer.build_inputs_with_special_tokens(content_chunk)
                special_mask = self.tokenizer.get_special_tokens_mask(
                    full_ids,
                    already_has_special_tokens=True,
                )
                if len(full_ids) > self.max_tokens:
                    raise RuntimeError("A Llama chunk exceeds the maximum token length")
                input_chunks.append(list(full_ids))
                special_chunks.append(list(special_mask))
                owners.append(owner)
        return input_chunks, special_chunks, np.asarray(owners, dtype=np.int64)

    def _forward_chunks(
        self,
        input_chunks: Sequence[Sequence[int]],
        special_chunks: Sequence[Sequence[int]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run model batches and store token-vector sums in CPU FP32."""

        all_sums: List[np.ndarray] = []
        all_counts: List[np.ndarray] = []
        cursor = 0
        current_batch_size = self.inference_batch_size
        while cursor < len(input_chunks):
            end = min(cursor + current_batch_size, len(input_chunks))
            batch_ids = input_chunks[cursor:end]
            batch_special = special_chunks[cursor:end]
            max_length = max(len(item) for item in batch_ids)
            pad_id = int(self.tokenizer.pad_token_id)
            ids = np.full((len(batch_ids), max_length), pad_id, dtype=np.int64)
            attention = np.zeros((len(batch_ids), max_length), dtype=np.int64)
            special = np.ones((len(batch_ids), max_length), dtype=np.bool_)
            for row, (token_ids, special_mask) in enumerate(zip(batch_ids, batch_special)):
                length = len(token_ids)
                ids[row, :length] = token_ids
                attention[row, :length] = 1
                special[row, :length] = np.asarray(special_mask, dtype=np.bool_)

            input_tensor = None
            attention_tensor = None
            special_tensor = None
            outputs = None
            valid = None
            counts = None
            hidden_float = None
            sums = None
            try:
                input_tensor = self.torch.as_tensor(ids, device=self.device)
                attention_tensor = self.torch.as_tensor(attention, device=self.device)
                special_tensor = self.torch.as_tensor(special, device=self.device)
                with self.torch.inference_mode():
                    outputs = self.model(
                        input_ids=input_tensor,
                        attention_mask=attention_tensor,
                        use_cache=False,
                        return_dict=True,
                    )
                valid = attention_tensor.bool() & (~special_tensor.bool())
                counts = valid.sum(dim=1)
                if bool((counts <= 0).any().item()):
                    raise ValueError("A Llama chunk has no non-special tokens available for pooling")
                hidden_float = outputs.last_hidden_state.float()
                sums = (hidden_float * valid.unsqueeze(-1).float()).sum(dim=1)
                cpu_sums = sums.cpu().numpy()
                cpu_counts = counts.cpu().numpy().astype(np.int64, copy=False)
                all_sums.append(cpu_sums)
                all_counts.append(cpu_counts)
                cursor = end
            except RuntimeError as error:
                is_oom = _is_cuda_oom(error)
                del sums, hidden_float, counts, valid, outputs
                del special_tensor, attention_tensor, input_tensor
                if not is_oom or current_batch_size <= 1:
                    raise
                current_batch_size = max(1, current_batch_size // 2)
                self.inference_batch_size = current_batch_size
                _clear_cuda_cache()
            else:
                del sums, hidden_float, counts, valid, outputs
                del special_tensor, attention_tensor, input_tensor

        return np.concatenate(all_sums, axis=0), np.concatenate(all_counts, axis=0)

    def encode(self, texts: Sequence[str]) -> EncodeBatchResult:
        """Encode original texts, combining long-text chunks into one token-weighted vector."""

        if not texts:
            return EncodeBatchResult(np.empty((0, self.dimension), dtype=np.float32))
        input_chunks, special_chunks, owners = self._text_chunks(texts)
        chunk_sums, chunk_counts = self._forward_chunks(input_chunks, special_chunks)
        embeddings = combine_chunk_sums(chunk_sums, chunk_counts, owners, len(texts))
        return EncodeBatchResult(embeddings=embeddings)


class MolFormerEncoder:
    """Encode SMILES as 768-dimensional MoLFormer first-token representations."""

    kind = "molformer"
    dimension = 768

    def __init__(
        self,
        model_dir: Path,
        device: str = "cuda:0",
        batch_size: int = 128,
        max_tokens: int = 202,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        try:
            import torch
            from transformers import AutoConfig, AutoModel, AutoTokenizer
        except ImportError as error:
            raise RuntimeError("torch or transformers is missing; MoLFormer cannot be loaded") from error

        require_molformer_transformers_compatibility()
        self.torch = torch
        (
            self.device,
            self.model_dtype,
            self.model_dtype_name,
            self.runtime_info,
        ) = describe_runtime(device, model_kind="molformer")
        self.inference_batch_size = batch_size
        self.max_tokens = max_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir),
            local_files_only=True,
            trust_remote_code=True,
            use_fast=True,
        )
        config = AutoConfig.from_pretrained(
            str(model_dir),
            local_files_only=True,
            trust_remote_code=True,
        )
        # Disable per-forward random-feature redrawing to make hashes reproducible across runs.
        self.torch.manual_seed(0)
        if self.device.startswith("cuda"):
            self.torch.cuda.manual_seed_all(0)
        config.deterministic_eval = True
        self.model = AutoModel.from_pretrained(
            str(model_dir),
            local_files_only=True,
            trust_remote_code=True,
            torch_dtype=self.model_dtype,
            low_cpu_mem_usage=True,
            config=config,
        )
        actual_dimension = int(getattr(self.model.config, "hidden_size", -1))
        if actual_dimension != self.dimension:
            raise ValueError("MoLFormer hidden dimension must be 768, got %s" % actual_dimension)
        self.model.to(self.device)
        self.model.eval()

    def _forward_tokenized(self, tokenized: Any) -> np.ndarray:
        """Reduce the model batch size automatically after an out-of-memory error."""

        total = int(tokenized["input_ids"].shape[0])
        outputs_list: List[np.ndarray] = []
        cursor = 0
        current_batch_size = self.inference_batch_size
        while cursor < total:
            end = min(cursor + current_batch_size, total)
            model_inputs = {
                name: value[cursor:end].to(self.device)
                for name, value in tokenized.items()
                if name in {"input_ids", "attention_mask", "token_type_ids"}
            }
            outputs = None
            cls_vector = None
            try:
                with self.torch.inference_mode():
                    outputs = self.model(**model_inputs, return_dict=True)
                cls_vector = outputs.last_hidden_state[:, 0, :]
                cpu_vectors = cls_vector.float().cpu().numpy()
                outputs_list.append(cpu_vectors)
                cursor = end
            except RuntimeError as error:
                is_oom = _is_cuda_oom(error)
                del cls_vector, outputs, model_inputs
                if not is_oom or current_batch_size <= 1:
                    raise
                current_batch_size = max(1, current_batch_size // 2)
                self.inference_batch_size = current_batch_size
                _clear_cuda_cache()
            else:
                del cls_vector, outputs, model_inputs
        return np.concatenate(outputs_list, axis=0)

    def encode(self, texts: Sequence[str]) -> EncodeBatchResult:
        """Truncate SMILES at 202 tokens and return per-record truncation audit information."""

        if not texts:
            return EncodeBatchResult(
                np.empty((0, self.dimension), dtype=np.float32),
                truncated=np.empty(0, dtype=np.bool_),
                token_counts=np.empty(0, dtype=np.int32),
            )
        token_counts = np.asarray(
            [len(self.tokenizer.encode(text, add_special_tokens=True)) for text in texts],
            dtype=np.int32,
        )
        truncated = token_counts > self.max_tokens
        tokenized = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_tokens,
            return_tensors="pt",
        )
        try:
            embeddings = self._forward_tokenized(tokenized)
        finally:
            del tokenized
        return EncodeBatchResult(
            embeddings=embeddings,
            truncated=truncated,
            token_counts=token_counts,
        )
