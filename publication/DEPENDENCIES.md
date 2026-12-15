# External inference/metric dependencies

None of these repositories or model checkpoints is required for
`python publication/reproduce.py --figures`.

## HuatuoGPT-Vision

The inference scripts use the upstream `llava` implementation from
https://github.com/FreedomIntelligence/HuatuoGPT-Vision.git at
`e1a52dcf6c0417f4b6ac1d378b01147280192fca`.

```bash
git clone https://github.com/FreedomIntelligence/HuatuoGPT-Vision.git downstream/assembly/vendor/HuatuoGPT-Vision
git -C downstream/assembly/vendor/HuatuoGPT-Vision checkout e1a52dcf6c0417f4b6ac1d378b01147280192fca
git -C downstream/assembly/vendor/HuatuoGPT-Vision apply ../../../../publication/huatuo_compatibility.patch
```

Install dependencies according to upstream instructions in a separate local-
inference environment. Configure the scripts' model/repository path options
when using another location. The patch preserves the existing local adapter;
the complete vendor repository and weights are intentionally omitted.

## UniEval

The notebook uses https://github.com/maszhongming/UniEval.git at
`d33e7b6cfebe97b2bafe435adbd818230d5a416a`.

```bash
git clone https://github.com/maszhongming/UniEval.git downstream/summarization/metrics/UniEval
git -C downstream/summarization/metrics/UniEval checkout d33e7b6cfebe97b2bafe435adbd818230d5a416a
```

Saved per-section UniEval scores are already included for offline reproduction.
No third-party source license is replaced by this repository's documentation.
