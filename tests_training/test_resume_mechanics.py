"""CPU synthetic check: resume restores the same updates as uninterrupted training."""
from pathlib import Path
import tempfile
import unittest

import torch
from transformers import WhisperConfig, WhisperForConditionalGeneration, Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback, set_seed

from common.paths import ROOT


class StopAfterSave(TrainerCallback):
    def on_save(self,args,state,control,**kwargs):
        if state.global_step == 2:
            control.should_training_stop=True


class ResumeMechanicsTests(unittest.TestCase):
    def test_cpu_checkpoint_restores_optimizer_scheduler_rng_and_step(self):
        torch.set_num_threads(2)
        generator=torch.Generator().manual_seed(123)
        data=[dict(input_features=torch.randn(80,32,generator=generator),labels=torch.tensor([1,4+i,2])) for i in range(6)]
        def trainer(directory,stop=False):
            set_seed(42)
            config=WhisperConfig(vocab_size=32,num_mel_bins=80,d_model=16,encoder_layers=1,decoder_layers=1,
                encoder_attention_heads=2,decoder_attention_heads=2,encoder_ffn_dim=32,decoder_ffn_dim=32,
                max_source_positions=16,max_target_positions=16,pad_token_id=0,bos_token_id=1,eos_token_id=2,
                decoder_start_token_id=1,suppress_tokens=[],begin_suppress_tokens=[],dropout=0.1)
            model=WhisperForConditionalGeneration(config)
            model.config.use_cache=False
            args=Seq2SeqTrainingArguments(output_dir=str(directory),max_steps=4,per_device_train_batch_size=1,
                gradient_accumulation_steps=2,learning_rate=1e-4,warmup_steps=1,optim="adafactor",max_grad_norm=0,
                use_cpu=True,report_to=[],save_strategy="steps",save_steps=2,logging_steps=1,disable_tqdm=True,
                dataloader_pin_memory=False,restore_callback_states_from_checkpoint=True,seed=42)
            return Seq2SeqTrainer(model=model,args=args,train_dataset=data,callbacks=[StopAfterSave()] if stop else [])
        with tempfile.TemporaryDirectory(dir=ROOT/"checkpoints") as folder:
            folder=Path(folder)
            uninterrupted=trainer(folder/"uninterrupted")
            uninterrupted.train()
            interrupted=trainer(folder/"interrupted",True)
            interrupted.train()
            self.assertEqual(interrupted.state.global_step,2)
            resumed=trainer(folder/"interrupted")
            resumed.train(resume_from_checkpoint=str(folder/"interrupted/checkpoint-2"))
            self.assertEqual(resumed.state.global_step,4)
            self.assertEqual(resumed.lr_scheduler.state_dict(),uninterrupted.lr_scheduler.state_dict())
            self.assertTrue(all(torch.equal(value,resumed.model.state_dict()[name]) for name,value in uninterrupted.model.state_dict().items()))


if __name__ == "__main__":
    unittest.main()
