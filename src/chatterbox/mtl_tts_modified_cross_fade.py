from dataclasses import dataclass
from pathlib import Path
import os
import time
from typing import Generator, Tuple, Optional, List

import librosa
import numpy as np
import torch
import perth
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from huggingface_hub import snapshot_download

from .models.t3 import T3
from .models.t3.modules.t3_config import T3Config
from .models.s3tokenizer import S3_SR, drop_invalid_tokens
from .models.s3gen import S3GEN_SR, S3Gen
from .models.tokenizers import MTLTokenizer
from .models.voice_encoder import VoiceEncoder
from .models.t3.modules.cond_enc import T3Cond

REPO_ID = "ResembleAI/chatterbox"

# Supported languages for the multilingual model
SUPPORTED_LANGUAGES = {
    "ar": "Arabic",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fi": "Finnish",
    "fr": "French",
    "he": "Hebrew",
    "hi": "Hindi",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "ms": "Malay",
    "nl": "Dutch",
    "no": "Norwegian",
    "pl": "Polish",
    "pt": "Portuguese",
    "ru": "Russian",
    "sv": "Swedish",
    "sw": "Swahili",
    "tr": "Turkish",
    "zh": "Chinese",
}


def punc_norm(text: str) -> str:
    """Quick cleanup func for punctuation from LLMs or noisy text."""
    if len(text) == 0:
        return "You need to add some text for me to talk."

    # Capitalise first letter
    if text[0].islower():
        text = text[0].upper() + text[1:]

    # Remove multiple spaces
    text = " ".join(text.split())

    # Replace uncommon punctuation
    punc_to_replace = [
        ("...", ", "),
        ("…", ", "),
        (":", ","),
        (" - ", ", "),
        (";", ", "),
        ("—", "-"),
        ("–", "-"),
        (" ,", ","),
        ("“", '"'),
        ("”", '"'),
        ("‘", "'"),
        ("’", "'"),
    ]
    for old_char_sequence, new_char in punc_to_replace:
        text = text.replace(old_char_sequence, new_char)

    # Add full stop if no ending punctuation
    text = text.rstrip(" ")
    sentence_enders = {".", "!", "?", "-", ",", "、", " ", "，", "。", "？", "！"}
    if not any(text.endswith(p) for p in sentence_enders):
        text += "."

    return text


@dataclass
class Conditionals:
    """
    Conditionals for T3 and S3Gen
    - T3 conditionals:
        - speaker_emb
        - clap_emb
        - cond_prompt_speech_tokens
        - cond_prompt_speech_emb
        - emotion_adv
    - S3Gen conditionals:
        - prompt_token
        - prompt_token_len
        - prompt_feat
        - prompt_feat_len
        - embedding
    """
    t3: T3Cond
    gen: dict

    def to(self, device):
        self.t3 = self.t3.to(device=device)
        for k, v in self.gen.items():
            if torch.is_tensor(v):
                self.gen[k] = v.to(device=device)
        return self

    def save(self, fpath: Path):
        arg_dict = dict(t3=self.t3.__dict__, gen=self.gen)
        torch.save(arg_dict, fpath)

    @classmethod
    def load(cls, fpath, map_location="cpu"):
        kwargs = torch.load(fpath, map_location=map_location, weights_only=True)
        return cls(T3Cond(**kwargs["t3"]), kwargs["gen"])


@dataclass
class StreamingMetrics:
    """Metrics for streaming TTS generation."""
    latency_to_first_chunk: Optional[float] = None
    rtf: Optional[float] = None
    total_generation_time: Optional[float] = None
    total_audio_duration: Optional[float] = None
    chunk_count: int = 0


class ChatterboxMultilingualTTS:
    ENC_COND_LEN = 6 * S3_SR
    DEC_COND_LEN = 10 * S3GEN_SR

    def __init__(
        self,
        t3: T3,
        s3gen: S3Gen,
        ve: VoiceEncoder,
        tokenizer: MTLTokenizer,
        device: str,
        conds: Conditionals = None,
    ):
        self.sr = S3GEN_SR  # sample rate of synthesized audio
        self.t3 = t3
        self.s3gen = s3gen
        self.ve = ve
        self.tokenizer = tokenizer
        self.device = device
        self.conds = conds
        self.watermarker = perth.PerthImplicitWatermarker()

        # State used for cross-chunk 20 ms crossfade (fixed length)
        # 0.02 * 24000 = 480 samples
        self._tail_size: int = int(0.02 * self.sr)  # 20 ms
        self._prev_tail: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Model loading helpers
    # ------------------------------------------------------------------
    @classmethod
    def get_supported_languages(cls):
        """Return dictionary of supported language codes and names."""
        return SUPPORTED_LANGUAGES.copy()

    @classmethod
    def from_local(cls, ckpt_dir, device) -> "ChatterboxMultilingualTTS":
        ckpt_dir = Path(ckpt_dir)

        ve = VoiceEncoder()
        ve.load_state_dict(torch.load(ckpt_dir / "ve.pt", weights_only=True))
        ve.to(device).eval()

        t3 = T3(T3Config.multilingual())
        t3_state = load_safetensors(ckpt_dir / "t3_mtl23ls_v2.safetensors")
        if "model" in t3_state.keys():
            t3_state = t3_state["model"][0]
        t3.load_state_dict(t3_state)
        t3.to(device).eval()

        s3gen = S3Gen()
        s3gen.load_state_dict(torch.load(ckpt_dir / "s3gen.pt", weights_only=True))
        s3gen.to(device).eval()

        tokenizer = MTLTokenizer(
            str(ckpt_dir / "grapheme_mtl_merged_expanded_v1.json")
        )

        conds = None
        if (builtin_voice := ckpt_dir / "conds.pt").exists():
            conds = Conditionals.load(builtin_voice).to(device)

        return cls(t3, s3gen, ve, tokenizer, device, conds=conds)

    @classmethod
    def from_pretrained(cls, device: torch.device) -> "ChatterboxMultilingualTTS":
        ckpt_dir = Path(
            snapshot_download(
                repo_id=REPO_ID,
                repo_type="model",
                revision="main",
                allow_patterns=[
                    "ve.pt",
                    "t3_mtl23ls_v2.safetensors",
                    "s3gen.pt",
                    "grapheme_mtl_merged_expanded_v1.json",
                    "conds.pt",
                    "Cangjie5_TC.json",
                ],
                token=os.getenv("HF_TOKEN"),
            )
        )
        return cls.from_local(ckpt_dir, device)

    # ------------------------------------------------------------------
    # Conditioning (voice, ref audio)
    # ------------------------------------------------------------------
    def prepare_conditionals(self, wav_fpath, exaggeration=0.5):
        """Prepare speaker / style conditionals from a reference wav."""
        s3gen_ref_wav, _sr = librosa.load(wav_fpath, sr=S3GEN_SR)
        ref_16k_wav = librosa.resample(
            s3gen_ref_wav, orig_sr=S3GEN_SR, target_sr=S3_SR
        )

        s3gen_ref_wav = s3gen_ref_wav[: self.DEC_COND_LEN]
        s3gen_ref_dict = self.s3gen.embed_ref(
            s3gen_ref_wav, S3GEN_SR, device=self.device
        )

        # Speech cond prompt tokens
        t3_cond_prompt_tokens = None
        if plen := self.t3.hp.speech_cond_prompt_len:
            s3_tokzr = self.s3gen.tokenizer
            t3_cond_prompt_tokens, _ = s3_tokzr.forward(
                [ref_16k_wav[: self.ENC_COND_LEN]], max_len=plen
            )
            t3_cond_prompt_tokens = torch.atleast_2d(
                t3_cond_prompt_tokens
            ).to(self.device)

        # Voice-encoder speaker embedding
        ve_embed = torch.from_numpy(
            self.ve.embeds_from_wavs([ref_16k_wav], sample_rate=S3_SR)
        )
        ve_embed = ve_embed.mean(axis=0, keepdim=True).to(self.device)

        t3_cond = T3Cond(
            speaker_emb=ve_embed,
            cond_prompt_speech_tokens=t3_cond_prompt_tokens,
            emotion_adv=exaggeration * torch.ones(1, 1, 1),
        ).to(device=self.device)

        self.conds = Conditionals(t3_cond, s3gen_ref_dict)

    # ------------------------------------------------------------------
    # Non-streaming full-synthesis
    # ------------------------------------------------------------------
    def generate(
        self,
        text,
        language_id,
        audio_prompt_path=None,
        exaggeration=0.5,
        cfg_weight=0.5,
        temperature=0.8,
        repetition_penalty=2.0,
        min_p=0.05,
        top_p=1.0,
    ):
        # Validate language_id
        if language_id and language_id.lower() not in SUPPORTED_LANGUAGES:
            supported_langs = ", ".join(SUPPORTED_LANGUAGES.keys())
            raise ValueError(
                f"Unsupported language_id '{language_id}'. "
                f"Supported languages: {supported_langs}"
            )

        if audio_prompt_path:
            self.prepare_conditionals(
                audio_prompt_path, exaggeration=exaggeration
            )
        else:
            assert (
                self.conds is not None
            ), "Please `prepare_conditionals` first or specify `audio_prompt_path`"

        # Update exaggeration if needed
        if float(exaggeration) != float(
            self.conds.t3.emotion_adv[0, 0, 0].item()
        ):
            _cond: T3Cond = self.conds.t3
            self.conds.t3 = T3Cond(
                speaker_emb=_cond.speaker_emb,
                cond_prompt_speech_tokens=_cond.cond_prompt_speech_tokens,
                emotion_adv=exaggeration * torch.ones(1, 1, 1),
            ).to(device=self.device)

        # Norm and tokenize text
        text = punc_norm(text)
        text_tokens = self.tokenizer.text_to_tokens(
            text, language_id=language_id.lower() if language_id else None
        ).to(self.device)
        text_tokens = torch.cat([text_tokens, text_tokens], dim=0)  # CFG

        sot = self.t3.hp.start_text_token
        eot = self.t3.hp.stop_text_token
        text_tokens = F.pad(text_tokens, (1, 0), value=sot)
        text_tokens = F.pad(text_tokens, (0, 1), value=eot)

        with torch.inference_mode():
            speech_tokens = self.t3.inference(
                t3_cond=self.conds.t3,
                text_tokens=text_tokens,
                max_new_tokens=1000,
                temperature=temperature,
                cfg_weight=cfg_weight,
                repetition_penalty=repetition_penalty,
                min_p=min_p,
                top_p=top_p,
            )
            speech_tokens = speech_tokens[0]
            speech_tokens = drop_invalid_tokens(speech_tokens)
            speech_tokens = speech_tokens.to(self.device)

            wav, _ = self.s3gen.inference(
                speech_tokens=speech_tokens, ref_dict=self.conds.gen
            )
            wav = wav.squeeze(0).detach().cpu().numpy()
            watermarked_wav = self.watermarker.apply_watermark(
                wav, sample_rate=self.sr
            )
        return torch.from_numpy(watermarked_wav).unsqueeze(0)

    # ------------------------------------------------------------------
    # Streaming token generator
    # ------------------------------------------------------------------
    def inference_stream(
        self,
        *,
        t3_cond: T3Cond,
        text_tokens: torch.Tensor,
        max_new_tokens=1000,
        temperature=0.8,
        cfg_weight=0.5,
        repetition_penalty=2.0,
        min_p=0.05,
        top_p=1.0,
        chunk_size=25,
    ) -> Generator[torch.Tensor, None, None]:
        """
        Streaming version of T3 inference that yields speech tokens in chunks.
        """
        from transformers.generation.logits_process import (
            TopPLogitsWarper,
            RepetitionPenaltyLogitsProcessor,
            MinPLogitsWarper,
        )

        text_tokens = torch.atleast_2d(text_tokens).to(
            dtype=torch.long, device=self.device
        )
        text_len = text_tokens.shape[1]
        MIN_TOKENS_BEFORE_EOS = int(text_len * 3.2)

        initial_speech_tokens = (
            self.t3.hp.start_speech_token * torch.ones_like(text_tokens[:, :1])
        )

        embeds, len_cond = self.t3.prepare_input_embeds(
            t3_cond=t3_cond,
            text_tokens=text_tokens,
            speech_tokens=initial_speech_tokens,
            cfg_weight=cfg_weight,
        )

        if not self.t3.compiled:
            from .models.t3.inference.alignment_stream_analyzer import (
                AlignmentStreamAnalyzer,
            )
            from .models.t3.inference.t3_hf_backend import T3HuggingfaceBackend

            alignment_stream_analyzer = None
            if self.t3.hp.is_multilingual:
                alignment_stream_analyzer = AlignmentStreamAnalyzer(
                    self.t3.tfmr,
                    None,
                    text_tokens_slice=(
                        len_cond,
                        len_cond + text_tokens.size(-1),
                    ),
                    alignment_layer_idx=9,
                    eos_idx=self.t3.hp.stop_speech_token,
                )

            patched_model = T3HuggingfaceBackend(
                config=self.t3.cfg,
                llama=self.t3.tfmr,
                speech_enc=self.t3.speech_emb,
                speech_head=self.t3.speech_head,
                alignment_stream_analyzer=alignment_stream_analyzer,
            )
            self.t3.patched_model = patched_model
            self.t3.compiled = True

        device = embeds.device
        bos_token = torch.tensor(
            [[self.t3.hp.start_speech_token]],
            dtype=torch.long,
            device=device,
        )
        bos_embed = self.t3.speech_emb(bos_token)
        bos_embed = bos_embed + self.t3.speech_pos_emb.get_fixed_embedding(0)
        bos_embed = torch.cat([bos_embed, bos_embed])

        inputs_embeds = torch.cat([embeds, bos_embed], dim=1)

        generated_ids = bos_token.clone()
        chunk_buffer: List[torch.Tensor] = []

        top_p_warper = TopPLogitsWarper(top_p=top_p)
        min_p_warper = MinPLogitsWarper(min_p=min_p)
        from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor
        repetition_penalty_processor = RepetitionPenaltyLogitsProcessor(
            penalty=float(repetition_penalty)
        )

        output = self.t3.patched_model(
            inputs_embeds=inputs_embeds,
            past_key_values=None,
            use_cache=True,
            output_attentions=True,
            output_hidden_states=True,
            return_dict=True,
        )
        past = output.past_key_values

        for i in range(max_new_tokens):
            logits_step = output.logits[:, -1, :]

            cond = logits_step[0:1, :]
            uncond = logits_step[1:2, :]
            cfg = torch.as_tensor(
                cfg_weight, device=cond.device, dtype=cond.dtype
            )
            logits = cond + cfg * (cond - uncond)

            if self.t3.patched_model.alignment_stream_analyzer is not None:
                if logits.dim() == 1:
                    logits = logits.unsqueeze(0)
                last_token = (
                    generated_ids[0, -1].item()
                    if len(generated_ids[0]) > 0
                    else None
                )
                logits = self.t3.patched_model.alignment_stream_analyzer.step(
                    logits, next_token=last_token
                )

            ids_for_proc = generated_ids[:1, ...]
            logits = repetition_penalty_processor(ids_for_proc, logits)

            if temperature != 1.0:
                logits = logits / temperature

            logits = min_p_warper(ids_for_proc, logits)
            logits = top_p_warper(ids_for_proc, logits)

            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            if next_token.dim() == 0:
                next_token = next_token.view(1, 1)
            elif next_token.dim() == 1:
                next_token = next_token.unsqueeze(0)
            elif next_token.dim() > 2:
                next_token = next_token.view(1, -1)

            chunk_buffer.append(next_token)
            generated_ids = torch.cat([generated_ids, next_token], dim=1)

            is_eos = (
                int(next_token.view(-1)) == self.t3.hp.stop_speech_token
            )

            if is_eos and i < MIN_TOKENS_BEFORE_EOS:
                continue

            if is_eos:
                if chunk_buffer:
                    yield torch.cat(chunk_buffer, dim=1)
                break

            if len(chunk_buffer) >= chunk_size:
                yield torch.cat(chunk_buffer, dim=1)
                chunk_buffer = []

            next_token_embed = self.t3.speech_emb(next_token)
            next_token_embed = next_token_embed + self.t3.speech_pos_emb.get_fixed_embedding(
                i + 1
            )
            next_token_embed = torch.cat([next_token_embed, next_token_embed])

            output = self.t3.patched_model(
                inputs_embeds=next_token_embed,
                past_key_values=past,
                output_attentions=True,
                output_hidden_states=True,
                return_dict=True,
            )
            past = output.past_key_values

    # ------------------------------------------------------------------
    # full-audio difference + true 20 ms crossfade via overlap-add
    # ------------------------------------------------------------------
    def _process_token_buffer(
        self,
        all_tokens_so_far: torch.Tensor,
        prev_total_samples: int,
        start_time: float,
        metrics: StreamingMetrics,
        print_metrics: bool,
        first_chunk: bool,
        first_fade_duration: float = 0.0,  # unused, kept for API compatibility
    ):
        """
        Turn ALL tokens seen so far into a new audio chunk by:
          1) running S3Gen on the full token sequence,
          2) taking only samples that haven't been sent yet,
          3) applying a fixed 20 ms overlap-add crossfade between the
             tail of the previous chunk and the head of the new chunk.
        No special first-chunk fade-in is applied (A2 behaviour).
        """

        if all_tokens_so_far is None or all_tokens_so_far.numel() == 0:
            return None, 0.0, False, prev_total_samples, first_chunk

        tokens = all_tokens_so_far.unsqueeze(0)
        clean_tokens = drop_invalid_tokens(tokens).to(self.device)
        if clean_tokens.numel() == 0:
            return None, 0.0, False, prev_total_samples, first_chunk

        wav, _ = self.s3gen.inference(
            speech_tokens=clean_tokens, ref_dict=self.conds.gen
        )
        wav = wav.squeeze(0).detach().cpu().numpy().astype(np.float32)

        total_len = len(wav)
        if prev_total_samples >= total_len:
            return None, 0.0, False, prev_total_samples, first_chunk

        new_audio = wav[prev_total_samples:]
        prev_total_samples = total_len

        if len(new_audio) == 0:
            return None, 0.0, False, prev_total_samples, first_chunk

        # ---- 20 ms overlap-add crossfade with previous tail (if any) ----
        if self._prev_tail is not None and len(self._prev_tail) > 0:
            N = min(self._tail_size, len(self._prev_tail), len(new_audio))
            if N > 0:
                # Hann-like fade from previous tail to new head
                n = np.arange(N, dtype=np.float32)
                # Hann window from 0..pi: smooth in/out
                fade_in = 0.5 - 0.5 * np.cos(np.pi * (n + 1) / N)  # 0..1
                fade_out = 1.0 - fade_in
                prev_tail_segment = self._prev_tail[-N:]
                new_head_segment = new_audio[:N]
                new_audio[:N] = prev_tail_segment * fade_out + new_head_segment * fade_in

        # Update stored tail for next chunk
        if len(new_audio) >= self._tail_size:
            self._prev_tail = new_audio[-self._tail_size :].copy()
        else:
            self._prev_tail = new_audio.copy()

        audio_duration = len(new_audio) / self.sr
        watermarked_chunk = self.watermarker.apply_watermark(
            new_audio, sample_rate=self.sr
        )
        audio_tensor = torch.from_numpy(
            watermarked_chunk.astype(np.float32)
        ).unsqueeze(0)

        if metrics.chunk_count == 0:
            metrics.latency_to_first_chunk = time.time() - start_time
            if print_metrics:
                print(
                    f"Latency to first chunk: {metrics.latency_to_first_chunk:.3f}s"
                )

        metrics.chunk_count += 1
        if first_chunk:
            first_chunk = False

        return audio_tensor, audio_duration, True, prev_total_samples, first_chunk

    # ------------------------------------------------------------------
    # Streaming public API
    # ------------------------------------------------------------------
    def generate_stream(
        self,
        text: str,
        language_id: str,
        audio_prompt_path: Optional[str] = None,
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
        temperature: float = 0.8,
        repetition_penalty: float = 2.0,
        min_p: float = 0.05,
        top_p: float = 1.0,
        chunk_size: int = 25,
        context_window: int = 50,   # kept for API compatibility, no longer used
        fade_duration: float = 0.0, # legacy arg; crossfade is fixed 20 ms
        print_metrics: bool = True,
    ) -> Generator[Tuple[torch.Tensor, StreamingMetrics], None, None]:
        """
        Streaming version of generate that yields audio chunks as they are generated,
        using full-audio difference and a fixed 20 ms overlap-add crossfade to guarantee
        continuous, click-free PCM.
        """

        # Reset compiled backend if needed
        if hasattr(self.t3, "patched_model"):
            self.t3.patched_model = None
            self.t3.compiled = False

        if language_id and language_id.lower() not in SUPPORTED_LANGUAGES:
            supported_langs = ", ".join(SUPPORTED_LANGUAGES.keys())
            raise ValueError(
                f"Unsupported language_id '{language_id}'. "
                f"Supported languages: {supported_langs}"
            )

        start_time = time.time()
        metrics = StreamingMetrics()

        if audio_prompt_path:
            self.prepare_conditionals(
                audio_prompt_path, exaggeration=exaggeration
            )
        else:
            assert (
                self.conds is not None
            ), "Please `prepare_conditionals` first or specify `audio_prompt_path`"

        if float(exaggeration) != float(
            self.conds.t3.emotion_adv[0, 0, 0].item()
        ):
            _cond: T3Cond = self.conds.t3
            self.conds.t3 = T3Cond(
                speaker_emb=_cond.speaker_emb,
                cond_prompt_speech_tokens=_cond.cond_prompt_speech_tokens,
                emotion_adv=exaggeration * torch.ones(1, 1, 1),
            ).to(device=self.device)

        text = punc_norm(text)
        text_tokens = self.tokenizer.text_to_tokens(
            text, language_id=language_id.lower() if language_id else None
        ).to(self.device)
        text_tokens = torch.cat([text_tokens, text_tokens], dim=0)  # CFG

        sot = self.t3.hp.start_text_token
        eot = self.t3.hp.stop_text_token
        text_tokens = F.pad(text_tokens, (1, 0), value=sot)
        text_tokens = F.pad(text_tokens, (0, 1), value=eot)

        total_audio_length = 0.0
        all_tokens_so_far = torch.empty(0, dtype=torch.long, device=self.device)

        prev_total_samples = 0
        first_chunk = True

        # reset crossfade state for this utterance
        self._prev_tail = None

        with torch.inference_mode():
            for token_chunk in self.inference_stream(
                t3_cond=self.conds.t3,
                text_tokens=text_tokens,
                max_new_tokens=1000,
                temperature=temperature,
                cfg_weight=cfg_weight,
                repetition_penalty=repetition_penalty,
                min_p=min_p,
                top_p=top_p,
                chunk_size=chunk_size,
            ):
                if token_chunk.dim() == 2:
                    token_chunk = token_chunk[0]
                token_chunk = token_chunk.squeeze()

                if all_tokens_so_far.numel() == 0:
                    all_tokens_so_far = token_chunk
                else:
                    all_tokens_so_far = torch.cat(
                        [all_tokens_so_far, token_chunk], dim=-1
                    )

                (
                    audio_tensor,
                    audio_duration,
                    success,
                    prev_total_samples,
                    first_chunk,
                ) = self._process_token_buffer(
                    all_tokens_so_far,
                    prev_total_samples,
                    start_time,
                    metrics,
                    print_metrics,
                    first_chunk,
                    first_fade_duration=0.0,
                )

                if success:
                    total_audio_length += audio_duration
                    yield audio_tensor, metrics

        metrics.total_generation_time = time.time() - start_time
        metrics.total_audio_duration = total_audio_length
        if total_audio_length > 0:
            metrics.rtf = metrics.total_generation_time / total_audio_length
            if print_metrics:
                print(
                    f"Total generation time: {metrics.total_generation_time:.3f}s"
                )
                print(
                    f"Total audio duration: {metrics.total_audio_duration:.3f}s"
                )
                print(f"RTF (Real-Time Factor): {metrics.rtf:.3f}")
                print(f"Total chunks yielded: {metrics.chunk_count}")

