from transformers import AutoModelForSequenceClassification, BitsAndBytesConfig
from petastorm.spark import SparkDatasetConverter
from huggingface_hub import login

from peft import get_peft_model, LoraConfig, TaskType
from tqdm import tqdm
import torchmetrics.classification as metrics

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.cuda.amp import GradScaler
import torch.multiprocessing as mp

from utils import print_gpu_utilization
from dataloader import TokenizeDataLoader
import os
import torch
import warnings
from dataclasses import dataclass, field
import re


hf_token = os.getenv("HF_TOKEN")
if hf_token:
    login(token=hf_token)
warnings.filterwarnings("ignore")
# save model in the rank0
# Torch Compile didn't work for peft model(lora adapters) with quantization
# huggingface transformer using model.to() to move model around didn't fully work

MODEL_OUTPUT_PATH = os.getenv("MODEL_OUTPUT_PATH", "/dbfs/demo/tag_classifier_model")


@dataclass
class Training_arguments:
    NUM_CLASS: int
    NUM_EPOCHS: int
    GRADIENT_ACCUMULATION_STEPS: int
    BATCH_SIZE: int
    LABEL_SMOOTH_FLAG: bool
    PRINT_STEPS: int
    TORCH_DTYPE: torch.Tensor
    MIXED_PRECISION: bool
    LEARNING_RATE: float = field(default=1e-3)
    GRADIENT_CHECKPOINTING: bool = field(default=True)


class NamedMulticlassAccuracy(metrics.MulticlassAccuracy):
    def __init__(self, name: str, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = name


def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"

    # initialize the process group
    dist.init_process_group("nccl", rank=rank, world_size=world_size)


def cleanup():
    dist.destroy_process_group()


def load_model(rank: int, train_args: Training_arguments):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=train_args.TORCH_DTYPE,
        bnb_4bit_use_double_quant=False,
    )

    if train_args.TORCH_DTYPE in [torch.float16, torch.bfloat16]:
        attn_implementation = "flash_attention_2"
    else:
        if re.search("\d+\.\d+\.\d", torch.__version__).group() > "2.1.1":
            attn_implementation = "sdpa"
        else:
            attn_implementation = "eager"

    # load all the model into one gpu for accelerate trainer to run
    llama_model = AutoModelForSequenceClassification.from_pretrained(
        "meta-llama/Meta-Llama-3-8B-Instruct",
        num_labels=train_args.NUM_CLASS,
        torch_dtype=train_args.TORCH_DTYPE,  # this is important to train with dataset
        device_map=f"cuda:{rank}",
        quantization_config=bnb_config,
        trust_remote_code=True,
        attn_implementation=attn_implementation,
    )
    # llama2 didn't provide pad_token, but this is really important to make sure which is last token
    # since classification model from transformers using last none padding token's hidden state as final output
    llama_model.config.pad_token_id = llama_model.config.eos_token_id

    llama_peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=16,
        lora_alpha=16,
        lora_dropout=0.1,
        bias="none",
        target_modules=[
            "k_proj",
            "q_proj",
            "v_proj",
        ],
    )
    llama_model = get_peft_model(llama_model, llama_peft_config)
    llama_model.config.use_cache = False

    for name, param in llama_model.named_parameters():
        if "score" in name:
            param.requires_grad = True

    return llama_model


def train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler | None,
    batch: dict[str, torch.Tensor],
    step: int,
    rank: int,
    world_size: int,
    train_args: Training_arguments,
    metrics: list[metrics.MulticlassAccuracy],
):
    if (step + 1) % train_args.GRADIENT_ACCUMULATION_STEPS == 0:
        if train_args.MIXED_PRECISION:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(**batch)
                if train_args.LABEL_SMOOTH_FLAG:
                    loss = (
                        torch.nn.functional.cross_entropy(
                            outputs.logits, batch["labels"], label_smoothing=0.2
                        )
                        / train_args.GRADIENT_ACCUMULATION_STEPS
                    )
                else:
                    loss = outputs.loss / train_args.GRADIENT_ACCUMULATION_STEPS
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        else:
            outputs = model(**batch)
            if train_args.LABEL_SMOOTH_FLAG:
                loss = (
                    torch.nn.functional.cross_entropy(
                        outputs.logits, batch["labels"], label_smoothing=0.2
                    )
                    / train_args.GRADIENT_ACCUMULATION_STEPS
                )
            else:
                loss = outputs.loss / train_args.GRADIENT_ACCUMULATION_STEPS
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

    else:
        if train_args.MIXED_PRECISION:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                with model.no_sync():
                    outputs = model(**batch)
                    if train_args.LABEL_SMOOTH_FLAG:
                        loss = (
                            torch.nn.functional.cross_entropy(
                                outputs.logits, batch["labels"], label_smoothing=0.2
                            )
                            / train_args.GRADIENT_ACCUMULATION_STEPS
                        )
                    else:
                        loss = outputs.loss / train_args.GRADIENT_ACCUMULATION_STEPS
                    scaler.scale(loss).backward()
        else:
            with model.no_sync():
                outputs = model(**batch)
                if train_args.LABEL_SMOOTH_FLAG:
                    loss = (
                        torch.nn.functional.cross_entropy(
                            outputs.logits, batch["labels"], label_smoothing=0.2
                        )
                        / train_args.GRADIENT_ACCUMULATION_STEPS
                    )
                else:
                    loss = outputs.loss / train_args.GRADIENT_ACCUMULATION_STEPS
                loss.backward()

    # Metrics updates
    preds = outputs.logits.detach()
    labels = batch["labels"]
    avg_loss = loss.detach().unsqueeze(0)
    for metric in metrics:
        metric.update(preds, labels)

    if rank == 0:
        gather_loss_list = [torch.zeros_like(avg_loss) for _ in range(world_size)]
        torch.distributed.gather(avg_loss, gather_list=gather_loss_list)
    else:
        torch.distributed.gather(avg_loss)

    return torch.concat(gather_loss_list).mean().item() if rank == 0 else None


def valid_step(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    rank: int,
    world_size: int,
    train_args: Training_arguments,
    metrics: list[metrics.MulticlassAccuracy],
):
    with torch.no_grad():
        outputs = model(**batch)
        if train_args.LABEL_SMOOTH_FLAG:
            loss = torch.nn.functional.cross_entropy(
                outputs.logits, batch["labels"], label_smoothing=0.2
            )
        else:
            loss = outputs.loss

    # Metrics updates
    preds = outputs.logits
    labels = batch["labels"]
    avg_loss = loss.unsqueeze(0)
    for metric in metrics:
        metric.update(preds, labels)

    if rank == 0:
        gather_loss_list = [torch.zeros_like(avg_loss) for _ in range(world_size)]
        torch.distributed.gather(avg_loss, gather_list=gather_loss_list)
    else:
        torch.distributed.gather(avg_loss)

    return torch.concat(gather_loss_list).mean().item() if rank == 0 else None


def print_metrics(metrics: list[metrics.MulticlassAccuracy]):
    log_str = ""
    for i, metric in enumerate(metrics):
        log_str += f"{metric.name}: {metric.compute().mean().item()}"
        if i != len(metrics) - 1:
            log_str += ", "
    return log_str


def ddp_train_loop(
    rank: int,
    world_size: int,
    n_workers: int,
    train_args: Training_arguments,
    converter_train_list: list[SparkDatasetConverter],
    converter_valid_list: list[SparkDatasetConverter],
    *args,
    **kwargs,
):
    if train_args.MIXED_PRECISION and train_args.TORCH_DTYPE != torch.float32:
        raise ValueError("Mixed precision is not supported for fp16 or bf16")

    setup(rank, world_size)
    torch.cuda.set_device(rank)

    llama_model = load_model(rank, train_args)
    if train_args.GRADIENT_CHECKPOINTING:
        # ddp doesn't support use_reentrant as True
        # only work on train mode ?
        # call method will dispatch all the hook, forward method won't, therefore utils.checkpoinint only apply on call method
        # intermediate values will be flushed once grads is calculated, if you want to keep, needs to retain_graph(variables)
        llama_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    # initiate ddp
    # Since we have parameters in the module(freezed) doesn't receive grads, need pass find_unused_parameters = True to mark it read to reduced
    llama_model = DistributedDataParallel(
        llama_model, device_ids=[rank], find_unused_parameters=True
    )

    # optimizer
    optimizer = torch.optim.AdamW(llama_model.parameters(), lr=train_args.LEARNING_RATE)
    # scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=5, eta_min=1e-6
    )
    # gradscaler
    scaler = GradScaler() if train_args.MIXED_PRECISION else None

    ## metrics
    acc_train = NamedMulticlassAccuracy(
        "acc_train",
        train_args.NUM_CLASS,
        top_k=1,
        average=None,
        multidim_average="global",
    ).to(rank)
    acc_top5_train = NamedMulticlassAccuracy(
        "acc_top5_train",
        train_args.NUM_CLASS,
        top_k=5,
        average=None,
        multidim_average="global",
    ).to(rank)
    train_metrics = [acc_train, acc_top5_train]

    acc_valid = NamedMulticlassAccuracy(
        "acc_valid",
        train_args.NUM_CLASS,
        top_k=1,
        average=None,
        multidim_average="global",
    ).to(rank)
    acc_top5_valid = NamedMulticlassAccuracy(
        "acc_top5_valid",
        train_args.NUM_CLASS,
        top_k=5,
        average=None,
        multidim_average="global",
    ).to(rank)
    valid_metrics = [acc_valid, acc_top5_valid]

    with converter_train_list[rank].make_torch_dataloader(
        batch_size=train_args.BATCH_SIZE / train_args.GRADIENT_ACCUMULATION_STEPS,
        num_epochs=1,
        workers_count=int(n_workers / world_size),
        data_loader_fn=TokenizeDataLoader,
        shuffle_row_drop_partitions=2,
        shuffling_queue_capacity=10000,
    ) as train_dataloader:
        for epoch in range(train_args.NUM_EPOCHS):
            if rank == 0:
                print(f"#############epoch{epoch} starts################", flush=True)
                learning_rate = optimizer.state_dict()["param_groups"][0]["lr"]
                print(f"current learning rate is {learning_rate}", flush=True)
            llama_model.train()
            train_loss = 0.0
            for num, batch in tqdm(enumerate(train_dataloader)):
                for k, v in batch.items():
                    if k == "labels":
                        batch[k] = v.to(device=f"cuda:{rank}", dtype=torch.long)
                    else:
                        batch[k] = v.to(f"cuda:{rank}")
                step_loss = train_step(
                    llama_model,
                    optimizer,
                    scaler,
                    batch,
                    num,
                    rank,
                    world_size,
                    train_args,
                    train_metrics,
                )
                if rank == 0:
                    train_loss = train_loss + ((step_loss - train_loss) / (num + 1))
                if (num + 1) % train_args.PRINT_STEPS == 0:
                    log_str = print_metrics(train_metrics)
                    if rank == 0:
                        print(
                            f"Epoch: {epoch}, Batch: {num}, Loss: {train_loss}",
                            flush=True,
                        )
                        print(log_str, flush=True)
                        print(
                            f"step {num} memory usage: {print_gpu_utilization()}",
                            flush=True,
                        )
            # Printing metrics after epoch done
            log_str = print_metrics(train_metrics)
            if rank == 0:
                print(
                    f"Epoch: {epoch} Training Ends! TraingLoss: {train_loss}",
                    flush=True,
                )
                print(log_str, flush=True)
                print(
                    f"Epoch {epoch} memory usage: {print_gpu_utilization()}", flush=True
                )

            with converter_valid_list[rank].make_torch_dataloader(
                batch_size=train_args.BATCH_SIZE
                / train_args.GRADIENT_ACCUMULATION_STEPS,
                num_epochs=1,
                workers_count=int(n_workers / world_size),
                data_loader_fn=TokenizeDataLoader,
                shuffle_row_drop_partitions=2,
                shuffling_queue_capacity=10000,
            ) as valid_dataloader:
                llama_model.eval()
                valid_loss = 0.0
                for num, batch in tqdm(enumerate(valid_dataloader)):
                    for k, v in batch.items():
                        if k == "labels":
                            batch[k] = v.to(device=f"cuda:{rank}", dtype=torch.long)
                        else:
                            batch[k] = v.to(f"cuda:{rank}")
                    step_loss = valid_step(
                        llama_model, batch, rank, world_size, train_args, valid_metrics
                    )
                    if rank == 0:
                        valid_loss = valid_loss + ((step_loss - valid_loss) / (num + 1))
            log_str = print_metrics(valid_metrics)
            if rank == 0:
                print(
                    f"Epoch: {epoch} Validation Ends! ValidLoss: {valid_loss}",
                    flush=True,
                )
                print(log_str, flush=True)
                llama_model.module.save_pretrained(MODEL_OUTPUT_PATH)

            # Updating learning rate
            scheduler.step()

            if epoch != train_args.NUM_EPOCHS - 1:
                acc_train.reset()
                acc_top5_train.reset()
                acc_valid.reset()
                acc_top5_valid.reset()
            else:
                acc_valid_class_accuracy = acc_valid.compute().numpy().tolist()
                acc_top5_valid_class_accuracy = (
                    acc_top5_valid.compute().numpy().tolist()
                )
                if rank == 0:
                    print(
                        f"acc_valid_class_accuracy:{acc_valid_class_accuracy}",
                        flush=True,
                    )
                    print(
                        f"acc_top5_valid_class_accuracy:{acc_top5_valid_class_accuracy}",
                        flush=True,
                    )

            dist.barrier()

    cleanup()