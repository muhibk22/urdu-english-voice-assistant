"""Offline training mechanics test with random tiny Whisper and synthetic tensors.

This is not pretrained fine-tuning, speech recognition evaluation or A1/A2.
"""
import json
import tempfile

from common.paths import ROOT


def main():
    import torch
    from transformers import WhisperConfig, WhisperForConditionalGeneration, Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed
    set_seed(42)
    torch.set_num_threads(4)
    config = WhisperConfig(vocab_size=32, num_mel_bins=80, d_model=32, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=64, decoder_ffn_dim=64,
        max_source_positions=16, max_target_positions=16, pad_token_id=0, bos_token_id=1,
        eos_token_id=2, decoder_start_token_id=1, suppress_tokens=[], begin_suppress_tokens=[])
    model = WhisperForConditionalGeneration(config)
    model.config.use_cache = False
    data = [{"input_features": torch.randn(80, 32), "labels": torch.tensor([1, 4, 5, 2])} for _ in range(2)]
    (ROOT/"checkpoints").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT/"checkpoints") as directory:
        args = Seq2SeqTrainingArguments(output_dir=directory, max_steps=1, per_device_train_batch_size=1,
            per_device_eval_batch_size=1, use_cpu=True, report_to=[], save_strategy="no", dataloader_pin_memory=False)
        before = model.model.encoder.conv1.weight.detach().clone()
        trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=data, eval_dataset=data)
        training = trainer.train()
        evaluation = trainer.evaluate()
        changed = not torch.equal(before, model.model.encoder.conv1.weight.detach())
        trainer.save_model(directory)
        reloaded = WhisperForConditionalGeneration.from_pretrained(directory)
        if not changed or not torch.isfinite(torch.tensor(training.training_loss)):
            raise RuntimeError("Training mechanics failed")
        if not torch.equal(model.model.encoder.conv1.weight, reloaded.model.encoder.conv1.weight):
            raise RuntimeError("Checkpoint round-trip failed")
        report = dict(purpose="Random tiny-model synthetic training mechanics only", steps=1, finite_loss=True,
            weights_changed=changed, checkpoint_reload_passed=True, cuda=torch.cuda.is_available(),
            training_loss=training.training_loss, evaluation_loss=evaluation["eval_loss"], pretrained=False, semester_data_used=False)
        (ROOT/"reports/checks/TRAINING_SMOKE_RESULT.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
