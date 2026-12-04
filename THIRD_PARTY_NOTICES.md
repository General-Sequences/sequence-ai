# Third-party notices

SequenceLink (the `sequence-ai` package) is licensed under the Apache License, Version 2.0. Parts of five of its components, of its voice package, and one of its examples,
are adapted from four other open-source projects, and the page `seq eval replay` serves carries other projects' files
unchanged. Each is named here with its license.

## openpi

- **Where:** `sequence_ai/network/frames.py`, `resize_image` with `mode="pad"`, and the reference it is compared with in
  `tests/network/test_frames.py`.
- **From:** `_resize_with_pad_pil` in
  `packages/openpi-client/src/openpi_client/image_tools.py` of
  [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi).
- **Why:** so that a frame resized here is, byte for byte, the frame openpi's own client sends.
- **Where:** `examples/serve_openpi_batched.py`, `batched`.
- **From:** `Policy.infer` in `src/openpi/policies/policy.py` of
  [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi).
- **Why:** so that each observation of a batch passes through the same transforms, and its output is the dict, that
  openpi's own `infer()` gives it.
- **License:** Apache License, Version 2.0, the same as this project's [LICENSE](LICENSE).

## InstinctFlash

- **Where:** `sequence_ai/engine/fused.py`, the norm, gated-activation and rotary-embedding kernels.
- **From:** `instinctflash/kernels/norm.py`, `instinctflash/kernels/activation.py` and
  `instinctflash/kernels/rope.py` of [General-Instinct/InstinctFlash](https://github.com/General-Instinct/InstinctFlash),
  at commit 34e1c60.
- **Why:** so that a norm, a gated activation and a rotary embedding each run as one kernel. Changed as the file's
  docstring says: the norm without the residual update, quantization and routing fused with it there; the gated
  activation reading two tensors and writing its result, with exact GELU added; the rotary embedding taking a model's
  own angle tables.
- **Where:** `sequence_ai/engine/fp8.py`, the E4M3 packing kernels and the recipe of `matmul`.
- **From:** `instinctflash/runtime/fp8_pack.py` and `instinctflash/runtime/torch_fp8_linear.py` of
  [General-Instinct/InstinctFlash](https://github.com/General-Instinct/InstinctFlash), at commit 34e1c60.
- **Why:** so that an input is packed to E4M3 with one scale per tensor and rounded as torch's own conversion rounds
  it. Changed as the file's docstring says: any plain linear layer of any float dtype, its forward replaced and the
  layer kept, with a calibration of which layers to run in E4M3.
- **License:** Apache License, Version 2.0, the same as this project's [LICENSE](LICENSE). The repository carries no
  NOTICE file.

## xDiT

- **Where:** `sequence_ai/engine/cfg_parallel.py`, a model's classifier-free guidance split between two processes; and
  `sequence_ai/engine/pipeline_parallel.py`, its patches of a diffusion transformer's tokens.
- **From:** `_process_cfg_split_batch` in `xfuser/model_executor/pipelines/base_pipeline.py` and `_backbone_forward` in
  `xfuser/model_executor/pipelines/pipeline_stable_diffusion_3.py`; for the patches, `update_and_get_kv_cache` and
  `_naive_cache_update` in `xfuser/core/cache_manager/cache_manager.py` and the token ranges of
  `xfuser/model_executor/pipefusion/layout.py` - all of [xdit-project/xDiT](https://github.com/xdit-project/xDiT), at
  commit 5558f7e.
- **Why:** so that a policy whose model runs its guidance's two halves as one batch runs each half on a GPU of its own;
  and so that a diffusion transformer's call of one observation is pipelined across GPUs, each patch's attention
  reading the other patches' keys and values as last computed. Changed as each file's docstring says: the guidance's
  split made around a model's call, not in a pipeline's own loop, the batch cut in half along its first dimension and
  the two outputs gathered back into the whole batch's; the patches' keys and values kept at the attention's call of
  `scaled_dot_product_attention`, for any block, and the stages run by PyTorch's own pipelining.
- **License:** Apache License, Version 2.0, the same as this project's [LICENSE](LICENSE). The repository carries no
  NOTICE file.

## flashpack

- **Where:** `sequence_ai/engine/load.py`, its file of tensors grouped by dtype in aligned blocks, and its reads of
  that file in parallel into pinned buffers copied to the GPU on streams of their own.
- **From:** `src/flashpack/parallel_read.py`, `src/flashpack/serialization.py` and `src/flashpack/constants.py` of
  [fal-ai/flashpack](https://github.com/fal-ai/flashpack), at commit d1db2a8f.
- **Why:** so that a model's weights are read in a few long reads of one contiguous file, in parallel. Changed as the
  file's docstring says: its own header and layout; whether to read through the page cache decided for each chunk, from
  the pages the kernel holds, in place of once for the whole file; JAX arrays, put on the device from memory; checkpoints read
  from safetensors, .pth and orbax.
- **License:** the MIT License, whose text and copyright notice follow.

```text
MIT License

Copyright (c) 2025 fal - Features and Labels, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Files the replay page carries unchanged

`seq eval replay` serves a page from `seq/_replay_player/player/`. Beside this project's own files it holds:

| Files | From | License |
|---|---|---|
| `assets/vendor/three/` | [three.js](https://github.com/mrdoob/three.js), Copyright © 2010-2026 three.js authors | MIT, in `assets/vendor/three/LICENSE.txt` |
| `assets/vendor/fzstd/` | [fzstd](https://github.com/101arrowz/fzstd), Copyright (c) 2020 Arjun Barrett | MIT, in `assets/vendor/fzstd/LICENSE.txt` |
| `assets/fonts/commissioner-*.woff2` | Copyright 2019 The Commissioner Project Authors (https://github.com/kosbarts/Commissioner) | SIL Open Font License 1.1, in `seq/_replay_player/licenses/OFL-commissioner.txt` |
| `assets/fonts/geist-*.woff2` | Copyright 2024 The Geist Project Authors (https://github.com/vercel/geist-font.git) | SIL Open Font License 1.1, in `seq/_replay_player/licenses/OFL-geist.txt` |
| `assets/fonts/jetbrains-mono-*.woff2` | Copyright 2020 The JetBrains Mono Project Authors (https://github.com/JetBrains/JetBrainsMono) | SIL Open Font License 1.1, in `seq/_replay_player/licenses/OFL-jetbrains-mono.txt` |

Each font's copyright notice and the full text of the SIL Open Font License, Version 1.1, travel with the fonts in
`seq/_replay_player/licenses/`, as the license asks; it is also at <https://openfontlicense.org>.

## LiveKit Agents

- **Where:** `sequence_ai/voice/vad.py`, the windows, thresholds, speech buffer and events of `Vad`.
- **From:** `VADStream._main_task` in `livekit-plugins/livekit-plugins-silero/livekit/plugins/silero/vad.py`, with
  `VADEvent` in `livekit-agents/livekit/agents/vad.py` and `ExpFilter.apply` in
  `livekit-agents/livekit/agents/utils/exp_filter.py`, of [livekit/agents](https://github.com/livekit/agents), release
  1.6.0.
- **Why:** so that speech starts and ends where LiveKit's Silero plugin says it does, on the same numbers. Changed as
  the file's docstring says: audio pushed and events returned with no event loop, no resampling, and the model run by
  another package.
- **Where:** `sequence_ai/voice/endpointing.py`, `Endpointing`, `DynamicEndpointing`, `ExpFilter`, `create_endpointing`
  and the wait of `Turn`.
- **From:** `BaseEndpointing`, `DynamicEndpointing` and `create_endpointing` in
  `livekit-agents/livekit/agents/voice/endpointing.py`, with `ExpFilter` in
  `livekit-agents/livekit/agents/utils/exp_filter.py`, the defaults of `livekit-agents/livekit/agents/voice/turn.py`
  and the end-of-turn wait of `livekit-agents/livekit/agents/voice/audio_recognition.py`, of
  [livekit/agents](https://github.com/livekit/agents), release 1.6.0.
- **Why:** so that a person's turn ends after the same wait as in a LiveKit session, with fixed endpointing or with
  dynamic. The turn-detector model is not carried over, so no turn waits `max_delay`.
- **Where:** `sequence_ai/voice/interruption.py`, `Interruption`.
- **From:** the interruption by audio activity, the pause and the false-interruption timer of
  `livekit-agents/livekit/agents/voice/agent_activity.py`, with the defaults of
  `livekit-agents/livekit/agents/voice/turn.py` and the echo canceller's warm-up of
  `livekit-agents/livekit/agents/voice/agent_session.py`, of [livekit/agents](https://github.com/livekit/agents),
  release 1.6.0.
- **Why:** so that a reply spoken over is paused, resumed or dropped by LiveKit's rules. Changed as the file's
  docstring says: actions returned to the session, and no adaptive mode, word count or realtime model.
- **Where:** `sequence_ai/voice/hearing.py`, the order in which `Hearing` tells the three of an event, and what it
  tells the endpointing of the agent's own speech.
- **From:** `_on_vad_event` and the final transcript of `livekit-agents/livekit/agents/voice/audio_recognition.py`, and
  `push_audio` of `livekit-agents/livekit/agents/voice/agent_activity.py`, of
  [livekit/agents](https://github.com/livekit/agents), release 1.6.0.
- **Why:** so that the session's hooks and the turn hear each event in LiveKit's order. Changed in one thing, as the
  file's docstring says: while a reply plays inside the echo canceller's warm-up LiveKit hears silence in the
  microphone's place; here the speech is still found, so that a robot can stop on it, and is taken for no words.
- **Where:** `sequence_ai/voice/session.py`, the early call of the language model and what becomes of it when the turn
  ends, tools run only once a reply may speak and for a bounded number of rounds, an interrupted reply kept as what
  was heard of it, the text transforms on the way to speech, `say` and `interrupt`.
- **From:** `on_preemptive_generation`, the end of a user's turn and the reply's tool steps in
  `livekit-agents/livekit/agents/voice/agent_activity.py`, with the defaults of
  `livekit-agents/livekit/agents/voice/turn.py` and `livekit-agents/livekit/agents/voice/agent_session.py`, and the
  one synthesis a sentence of `livekit-agents/livekit/agents/tts/stream_adapter.py`, of
  [livekit/agents](https://github.com/livekit/agents), release 1.6.0.
- **Why:** so that a reply is begun, spoken, acted on and dropped by LiveKit's rules. Changed as the file's docstring
  says: threads in place of an event loop, a turn that waits for text still on its way, a sound that was no words not
  taken for the beginning of the next turn, and a failure of every speech-to-text model reported and counted as
  nothing heard.
- **Where:** `sequence_ai/voice/sentences.py`, `split_sentences`, the buffer of `Sentences`, and `heard`.
- **From:** `split_sentences` in `livekit-agents/livekit/agents/tokenize/_basic_sent.py`, `BufferedTokenStream` in
  `livekit-agents/livekit/agents/tokenize/token_stream.py`, and the pacing of words against a reply's audio in
  `livekit-agents/livekit/agents/voice/transcription/synchronizer.py`, of
  [livekit/agents](https://github.com/livekit/agents), release 1.6.0.
- **Why:** so that a reply is cut into the same sentences, at the same lengths, as LiveKit hands its text-to-speech,
  and an interrupted reply is kept up to the word its sound stopped at. The buffer returns its sentences with no
  channel; a word's syllables are counted as its groups of vowels, where LiveKit hyphenates it with a table of
  patterns for English, and the rate is each sentence's own.
- **Where:** `sequence_ai/voice/playout.py`, what `Playout` answers to.
- **From:** `AudioOutput` in `livekit-agents/livekit/agents/voice/io.py`, of
  [livekit/agents](https://github.com/livekit/agents), release 1.6.0.
- **Why:** so that a reply's audio is written, held, played on and dropped as a LiveKit audio output's is. It is one
  buffer that is read, where LiveKit's pushes frames to a room or a device.
- **Where:** `sequence_ai/voice/filters.py`, `filter_markdown` and `filter_emoji`.
- **From:** `filter_markdown` and `filter_emoji` in `livekit-agents/livekit/agents/voice/transcription/filters.py`,
  with the cases of `tests/test_transcription_filter.py`, of [livekit/agents](https://github.com/livekit/agents),
  release 1.6.0.
- **Why:** so that the text a voice reads has lost the same marks and emoji as in a LiveKit session. Changed as the
  file's docstring says: plain generators over a plain iterable where LiveKit's are asynchronous.
- **Where:** `sequence_ai/voice/speakers.py`, how loud a stretch of speech is, a speaker's level, and the formats and
  the suppression of `Speakers`.
- **From:** `MultiSpeakerAdapter`, `PrimarySpeakerDetectionOptions` and `_PrimarySpeakerDetector` in
  `livekit-agents/livekit/agents/stt/multi_speaker_adapter.py`, of [livekit/agents](https://github.com/livekit/agents),
  release 1.6.0.
- **Why:** so that the primary speaker is told from background voices by level, with LiveKit's numbers and defaults.
  Changed as the file's docstring says: one call of speech-to-text for each thing said, where a speaker's number does
  not last, so the primary speaker is known from one to the next by their level alone.
- **Where:** `sequence_ai/voice/pacing.py`, the two numbers of `Pacing` and its rule.
- **From:** `SentenceStreamPacer` and `StreamPacerWrapper._send_task` in
  `livekit-agents/livekit/agents/tts/stream_pacer.py`, of [livekit/agents](https://github.com/livekit/agents), release
  1.6.0.
- **Why:** so that a paced reply sends its sentences to be spoken when LiveKit's does, in batches of the same length.
  Changed as the file's docstring says: what is left to play is the playout's own count, and nothing is sent while a
  reply is held.
- **License:** Apache License, Version 2.0, the same as this project's [LICENSE](LICENSE). Copyright 2023 LiveKit, Inc.
