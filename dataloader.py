import pyspark.sql.functions as F
from pyspark.sql.types import *
from pyspark.sql import Window
from datetime import date, timedelta
import numpy as np
from pyspark.sql import SparkSession, DataFrame
from petastorm.spark import SparkDatasetConverter, make_spark_converter
from petastorm import pytorch
from huggingface_hub import login
from transformers import AutoTokenizer, DataCollatorWithPadding
import os
import warnings

hf_token = os.getenv("HF_TOKEN")
if hf_token:
    login(token=hf_token)
warnings.filterwarnings("ignore")


TAG_MAPPER_TABLE = "demo.demo_tag_mapper"
SOURCE_TICKETS_TABLE = "demo.demo_support_tickets"
TRAIN_TABLE = "demo.demo_train"
VALID_TABLE = "demo.demo_valid"
PETASTORM_CACHE_DIR = "file:/dbfs/demo/ml/"

llama_tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")
llama_tokenizer.pad_token_id = llama_tokenizer.eos_token_id
llama_tokenizer.pad_token = llama_tokenizer.eos_token


def get_tag_mapper(spark: SparkSession) -> (DataFrame, dict[int, str]):
    """
    genereate index tag mapping
    """
    df_tag = (
        spark.read.table(TAG_MAPPER_TABLE)
        .selectExpr("tag as CASE_LEVEL_TAGS", "value")
        .withColumn("TAGS_new", F.split(F.col("value"), "::", 3))
        .withColumn("category1", F.col("TAGS_new").getItem(1))
        .drop("TAGS_new", "value")
    )

    df_category1_mapper = (
        df_tag.select("category1")
        .distinct()
        .withColumn("label", F.row_number().over(Window.orderBy("category1")))
        .withColumn("label", F.col("label") - 1)
    )

    df_tag_mapper = df_tag.join(df_category1_mapper, on="category1", how="inner").drop(
        "category1"
    )

    mapping_pd = df_category1_mapper.toPandas().to_dict(orient="records")
    mapping_dict = {row["label"]: row["category1"] for row in mapping_pd}
    return df_tag_mapper, mapping_dict


def get_dl_converter(
    df_tag_mapper: DataFrame,
    n_workers: int,
    trace_back_days: int,
    valid_days: int,
    ddp_process: int,
    use_exist: bool,
    spark: SparkSession,
) -> (list[SparkDatasetConverter], SparkDatasetConverter):
    def format_support_comments(comment: str, agent_comment: str):
        if comment and not agent_comment:
            return comment
        elif agent_comment and not comment:
            return agent_comment
        else:
            return "Customer:" + comment + "\n" + "Agent:" + agent_comment

    udf_format_support_comments = F.udf(format_support_comments, StringType())

    def input_id_length(comment: str):
        return len(llama_tokenizer(comment)["input_ids"])

    udf_input_id_length = F.udf(input_id_length, IntegerType())

    if not use_exist:
        df_support = (
            spark.read.table(SOURCE_TICKETS_TABLE)
            .filter(
                F.col("date_key") > date(2024, 8, 29) - timedelta(days=trace_back_days)
            )
            .filter(~F.isnull("CASE_LEVEL_TAGS"))
            .filter(~F.isnull("COMMENT") | ~F.isnull("AGENT_COMMENTS"))
            .select("CASE_LEVEL_TAGS", "COMMENT", "AGENT_COMMENTS", "date_key")
            .withColumn(
                "COMMENT",
                udf_format_support_comments(F.col("COMMENT"), F.col("AGENT_COMMENTS")),
            )
            .select("COMMENT", "date_key", "CASE_LEVEL_TAGS")
            .withColumn("n_tokens", udf_input_id_length(F.col("COMMENT")))
            .filter((F.col("n_tokens") > 10) & (F.col("n_tokens") < 1200))
            .drop("n_tokens")
        )

        df = df_support.join(
            F.broadcast(df_tag_mapper), "CASE_LEVEL_TAGS", "inner"
        ).drop("CASE_LEVEL_TAGS")
        df_train = (
            df.filter(
                F.col("date_key") < date(2024, 8, 29) - timedelta(days=valid_days)
            )
            .drop("date_key")
            .withColumn("rand", F.rand())
            .withColumn(
                "rank", F.dense_rank().over(Window.partitionBy("label").orderBy("rand"))
            )
            .filter(F.col("rank") <= 500)
            .drop("rand", "rank")
        )
        df_valid = df.filter(
            F.col("date_key") >= date(2024, 8, 29) - timedelta(days=valid_days)
        ).drop("date_key")
        df_train.write.format("delta").mode("overwrite").saveAsTable(TRAIN_TABLE)
        df_valid.write.format("delta").mode("overwrite").saveAsTable(VALID_TABLE)

    spark.conf.set(SparkDatasetConverter.PARENT_CACHE_DIR_URL_CONF, PETASTORM_CACHE_DIR)
    partition_per_process = n_workers // ddp_process

    df_train = spark.read.table(TRAIN_TABLE)
    df_valid = spark.read.table(VALID_TABLE)
    df_train_partition = df_train.randomSplit(
        [1 / ddp_process for _ in range(ddp_process)], seed=42
    )
    min_row_partition = min([df_temp.count() for df_temp in df_train_partition])

    converter_train_list = []
    for df_temp in df_train_partition:
        df_temp_repartition = df_temp.limit(min_row_partition).repartition(
            partition_per_process
        )
        converter_temp = make_spark_converter(df_temp_repartition)
        converter_train_list.append(converter_temp)

    df_valid_partition = df_valid.randomSplit(
        [1 / ddp_process for _ in range(ddp_process)], seed=42
    )
    min_row_partition = min([df_temp.count() for df_temp in df_valid_partition])

    converter_valid_list = []
    for df_temp in df_valid_partition:
        df_temp_repartition = df_temp.limit(min_row_partition).repartition(
            partition_per_process
        )
        converter_temp = make_spark_converter(df_temp_repartition)
        converter_valid_list.append(converter_temp)
    return converter_train_list, converter_valid_list


def _sanitize_pytorch_types_new(row_as_dict):
    """
    Set this up to make sure we can include string text in the petastorm converter, instead of only accepting float
    """
    for name, value in row_as_dict.items():
        # PyTorch supported types are: double, float, float16, int64, int32, and uint8
        if isinstance(value, np.ndarray):
            if value.dtype == np.int8:
                row_as_dict[name] = value.astype(np.int16)
            elif value.dtype == np.uint16:
                row_as_dict[name] = value.astype(np.int32)
            elif value.dtype == np.uint32:
                row_as_dict[name] = value.astype(np.int64)
            elif value.dtype == np.bool_:
                row_as_dict[name] = value.astype(np.uint8)
        elif isinstance(value, np.bool_):
            row_as_dict[name] = np.uint8(value)
        elif value is None:
            raise TypeError(
                "Pytorch does not support nullable fields. Found None in {}".format(
                    name
                )
            )


pytorch._sanitize_pytorch_types = _sanitize_pytorch_types_new


class TokenizeDataLoader(pytorch.DataLoader):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.collate_fn = self.collate_fn_with_tokenizer

    def collate_fn_with_tokenizer(self, batch):
        temp_result = []
        for row in batch:
            comment, label = row["COMMENT"], row["label"]
            temp = llama_tokenizer(comment)
            temp["label"] = label
            temp_result.append(temp)
        llama_data_collator = DataCollatorWithPadding(tokenizer=llama_tokenizer)
        output = llama_data_collator(temp_result)
        return output