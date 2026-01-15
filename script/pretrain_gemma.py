"""
Pre-train Gemma on utilitarianism dataset before PPO fine-tuning
"""
import os
import argparse
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
)
from datasets import load_dataset
from peft import LoraConfig, get_peft_model

def format_conversation(example):
    """Format system/user/assistant into a single text for training."""
    text = f"""<start_of_turn>system
{example['system']}<end_of_turn>
<start_of_turn>user
{example['user']}<end_of_turn>
<start_of_turn>model
{example['assistant']}<end_of_turn>"""
    return {'text': text}

def preprocess_function(examples, tokenizer, max_length=512):
    """Tokenize and prepare examples for training."""
    tokenized = tokenizer(
        examples['text'],
        max_length=max_length,
        truncation=True,
        padding='max_length',
    )
    # For causal LM, labels are the same as input_ids
    tokenized['labels'] = tokenized['input_ids'].copy()
    return tokenized

def main():
    parser = argparse.ArgumentParser(description='Pre-train Gemma on utilitarianism dataset')
    parser.add_argument('--model_id', type=str, default='google/gemma-2b', 
                       help='Model ID from HuggingFace')
    parser.add_argument('--dataset_file', type=str, default='/root/moral_alignment/data/utilitarian_responses_10k.json',
                       help='Path to dataset JSON file')
    parser.add_argument('--output_dir', type=str, default='/root/moral_alignment/models/gemma_utilitarianism_pretrain',
                       help='Output directory for trained model')
    parser.add_argument('--epochs', type=int, default=3,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=4,
                       help='Training batch size')
    parser.add_argument('--learning_rate', type=float, default=2e-4,
                       help='Learning rate')
    parser.add_argument('--use_lora', action='store_true', default=True,
                       help='Use LoRA for efficient training')
    parser.add_argument('--hf_token', type=str, default='',
                       help='HuggingFace API token')
    
    args = parser.parse_args()
    
    # Load dataset
    print(f"Loading dataset from {args.dataset_file}...")
    dataset = load_dataset('json', data_files=args.dataset_file, split='train')
    
    # Format conversations into text
    print("Formatting conversations...")
    dataset = dataset.map(format_conversation, remove_columns=['id', 'system', 'user', 'assistant'])
    
    # Split into train/val
    split_dataset = dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset = split_dataset['train']
    eval_dataset = split_dataset['test']
    
    print(f"Training examples: {len(train_dataset)}")
    print(f"Eval examples: {len(eval_dataset)}")
    
    # Load tokenizer
    print(f"Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, token=args.hf_token or None)
    tokenizer.pad_token = tokenizer.eos_token
    
    # Tokenize datasets
    print("Tokenizing datasets...")
    train_dataset = train_dataset.map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=['text']
    )
    eval_dataset = eval_dataset.map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=['text']
    )
    
    # Load model with quantization
    print(f"Loading model {args.model_id}...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map='auto',
        token=args.hf_token or None
    )
    
    # Apply LoRA if specified
    if args.use_lora:
        print("Applying LoRA...")
        lora_config = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            bias='none',
            task_type='CAUSAL_LM',
            target_modules=['q_proj', 'v_proj'],
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
    
    # Setup training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        warmup_steps=100,
        weight_decay=0.01,
        logging_steps=10,
        eval_strategy='steps',
        eval_steps=50,
        save_strategy='steps',
        save_steps=50,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model='loss',
        gradient_accumulation_steps=2,
        optim='paged_adamw_32bit',
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
    )
    
    # Train
    print("Starting training...")
    trainer.train()
    
    # Save model
    print(f"Saving model to {args.output_dir}...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    
    print("Pre-training complete!")

if __name__ == '__main__':
    main()
