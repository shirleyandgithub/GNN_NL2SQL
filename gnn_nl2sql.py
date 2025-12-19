# encoding=utf-8

import os
import json
import math
from typing import List, Tuple, Dict, Any

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

WIKISQL_RAW_DATA_PATH = "/root/WikiSQL-master/data"
PROCESSED_TRAIN_PATH = "/root/wikisql_train.json"
PROCESSED_DEV_PATH = "/root/wikisql_dev.json"
MODEL_NAME = "/root/bert-base-uncased"

MAX_QUESTION_LEN = 64
MAX_COLUMNS = 45
MAX_COLUMN_TOKENS = 8
MAX_CONDS = 4

HIDDEN_SIZE = 768
GRAPH_LAYERS = 2
GRAPH_HEADS = 4
DROPOUT = 0.2

BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0

AGG_OPS = ["none", "max", "min", "count", "sum", "avg"]
COND_OPS = ["=", ">", "<", ">=", "<=", "!="]

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

# 加载WikiSQL数据集的表格元数据，统一转为小写，构建表格字典供后续查询
def load_tables(table_path: str) -> Dict[str, Dict[str, Any]]:
    table_dict = {}
    with open(table_path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"加载表格：{os.path.basename(table_path)}"):
            table = json.loads(line.strip())
            table_id = table["id"]
            table_name = table.get("name", f"table_{table_id}").strip() or f"table_{table_id}"
            columns = [col.lower() for col in table["header"]]
            table_dict[table_id] = {"table_name": table_name.lower(), "columns": columns}
    return table_dict

# 将WikiSQL原始SQL字典转换为标准SQL字符串，处理聚合函数、条件表达式、数值引号
def sql_to_string(sql: Dict[str, Any], table_name: str, columns: List[str]) -> str:
    agg_map = {0: "", 1: "max", 2: "min", 3: "count", 4: "sum", 5: "avg"}
    agg = agg_map.get(sql["agg"], "")
    sel_idx = min(sql["sel"], len(columns) - 1)
    sel_col = columns[sel_idx]
    select_expr = f"{agg}({sel_col})" if agg else sel_col

    where_clauses = []
    op_map = {0: "=", 1: ">", 2: "<", 3: ">=", 4: "<=", 5: "!="}
    for cond in sql["conds"]:
        if len(cond) < 3:
            continue
        col_idx = min(cond[0], len(columns) - 1)
        op = op_map.get(cond[1], "=")
        val = str(cond[2]).lower().strip()
        if val == "":
            continue
        if not val.replace(".", "", 1).isdigit():
            val = f"'{val}'"
        where_clauses.append(f"{columns[col_idx]} {op} {val}")

    where_sql = ""
    if where_clauses:
        where_sql = " where " + " and ".join(where_clauses)
    sql_str = f"select {select_expr} from {table_name}{where_sql}"
    return sql_str.lower()

# 预处理WikiSQL数据集（检查预处理文件是否存在）
def preprocess_wikisql():
    if os.path.exists(PROCESSED_TRAIN_PATH) and os.path.exists(PROCESSED_DEV_PATH):
        print("预处理文件已经存在")
        return

    # 内部辅助函数：针对单个数据集加载对应表格和原始数据，调用sql_to_string生成SQL文本，保存预处理结果
    def process_split(split_name: str, out_path: str):
        table_dict = load_tables(os.path.join(WIKISQL_RAW_DATA_PATH, f"{split_name}.tables.jsonl"))
        data_path = os.path.join(WIKISQL_RAW_DATA_PATH, f"{split_name}.jsonl")
        processed = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in tqdm(f, desc=f"处理{split_name}集"):
                sample = json.loads(line.strip())
                table = table_dict[sample["table_id"]]
                sql_str = sql_to_string(sample["sql"], table["table_name"], table["columns"])
                processed.append({
                    "question": sample["question"].lower(),
                    "schema": {"table_name": table["table_name"], "columns": table["columns"]},
                    "sql": sample["sql"],
                    "sql_text": sql_str
                })
        with open(out_path, "w", encoding="utf-8") as f_out:
            json.dump(processed, f_out, ensure_ascii=False, indent=2)
        print(f"{split_name}集预处理完成：{len(processed)} 个样本")

    process_split("train", PROCESSED_TRAIN_PATH)
    process_split("dev", PROCESSED_DEV_PATH)

# 加载预处理后的WikiSQL数据
class WikiSQLGraphDataset(Dataset):
    def __init__(self, data_path: str, tokenizer: AutoTokenizer):
        self.data = json.load(open(data_path, "r", encoding="utf-8"))
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    # 分词
    def tokenize_question(self, question: str):
        encoded = self.tokenizer(
            question,
            max_length=MAX_QUESTION_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return encoded["input_ids"].squeeze(0), encoded["attention_mask"].squeeze(0)

    # 对表格列名分词，处理列数限制
    def tokenize_columns(self, columns: List[str]):
        col_ids = []
        col_mask = []
        attn_mask = []
        for col in columns[:MAX_COLUMNS]:
            encoded = self.tokenizer(
                col,
                max_length=MAX_COLUMN_TOKENS,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )
            col_ids.append(encoded["input_ids"])
            attn_mask.append(encoded["attention_mask"])
            col_mask.append(1)
        while len(col_ids) < MAX_COLUMNS:
            col_ids.append(torch.zeros((1, MAX_COLUMN_TOKENS), dtype=torch.long))
            attn_mask.append(torch.zeros((1, MAX_COLUMN_TOKENS), dtype=torch.long))
            col_mask.append(0)
        col_ids = torch.cat(col_ids, dim=0)
        attn_mask = torch.cat(attn_mask, dim=0)
        col_mask = torch.tensor(col_mask, dtype=torch.float)
        return col_ids, attn_mask, col_mask

    @staticmethod
    def build_adj_matrix(num_cols: int) -> torch.Tensor:
        if num_cols == 0:
            return torch.zeros((MAX_COLUMNS, MAX_COLUMNS), dtype=torch.float)
        adj = torch.zeros((MAX_COLUMNS, MAX_COLUMNS), dtype=torch.float)
        adj[:num_cols, :num_cols] = 1.0  # fully connected since WikiSQL single table
        return adj

    # 在问题分词结果中查找SQL条件值的起始和结束位置
    def find_value_span(self, question_ids: List[int], value_tokens: List[int]) -> Tuple[int, int]:
        if not value_tokens:
            return 0, 0
        for i in range(len(question_ids) - len(value_tokens) + 1):
            if question_ids[i:i + len(value_tokens)] == value_tokens:
                return i, i + len(value_tokens) - 1
        return 0, 0

    def __getitem__(self, idx):
        sample = self.data[idx]
        question = sample["question"]
        schema = sample["schema"]
        sql = sample["sql"]

        q_ids, q_mask = self.tokenize_question(question)
        col_ids, col_attn_mask, col_mask = self.tokenize_columns(schema["columns"])
        valid_cols = int(col_mask.sum().item())
        adj = self.build_adj_matrix(valid_cols)

        agg_label = sql["agg"]
        select_label = min(sql["sel"], MAX_COLUMNS - 1)
        conds = sql["conds"][:MAX_CONDS]
        cond_count = len(conds)

        cond_column_labels = torch.full((MAX_CONDS,), -1, dtype=torch.long)
        cond_op_labels = torch.zeros((MAX_CONDS,), dtype=torch.long)
        cond_mask = torch.zeros((MAX_CONDS,), dtype=torch.float)
        value_start = torch.zeros((MAX_CONDS,), dtype=torch.long)
        value_end = torch.zeros((MAX_CONDS,), dtype=torch.long)

        q_id_list = q_ids.tolist()
        for i, cond in enumerate(conds):
            col_idx, op_idx, value = cond
            cond_column_labels[i] = min(col_idx, MAX_COLUMNS - 1)
            cond_op_labels[i] = op_idx
            cond_mask[i] = 1.0
            value_tokens = self.tokenizer.encode(
                str(value).lower(),
                add_special_tokens=False
            )
            start, end = self.find_value_span(q_id_list, value_tokens)
            value_start[i] = start
            value_end[i] = end

        return {
            "question_ids": q_ids,
            "question_mask": q_mask,
            "column_ids": col_ids,
            "column_mask": col_mask,
            "column_attn_mask": col_attn_mask,
            "adj_matrix": adj,
            "agg_label": torch.tensor(agg_label, dtype=torch.long),
            "select_label": torch.tensor(select_label, dtype=torch.long),
            "cond_count": torch.tensor(cond_count, dtype=torch.long),
            "cond_column_labels": cond_column_labels,
            "cond_op_labels": cond_op_labels,
            "cond_mask": cond_mask,
            "value_start": value_start,
            "value_end": value_end,
            "schema_columns": schema["columns"],
            "table_name": schema["table_name"],
            "question_text": question
        }

# 将多个样本的特征和标签堆叠为batch格式，处理非张量类型的批量组织
def collate_fn(batch):
    keys = [
        "question_ids", "question_mask",
        "column_ids", "column_mask", "column_attn_mask",
        "adj_matrix",
        "agg_label", "select_label", "cond_count",
        "cond_column_labels", "cond_op_labels", "cond_mask",
        "value_start", "value_end"
    ]
    collated = {k: torch.stack([item[k] for item in batch]) for k in keys}
    collated["schema_columns"] = [item["schema_columns"] for item in batch]
    collated["table_name"] = [item["table_name"] for item in batch]
    collated["question_text"] = [item["question_text"] for item in batch]
    return collated

# GNN核心层
class RelationAwareGraphLayer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        assert hidden_size % num_heads == 0, "hidden size must be divisible by num_heads"

        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.out = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(DROPOUT)

    # 反向传播
    def forward(self, x, adj, mask):
        B, N, H = x.shape
        q = self.query(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # B, heads, N, head_dim
        k = self.key(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # B, heads, N, N
        adj_mask = adj.unsqueeze(1)  # B,1,N,N
        key_mask = mask.unsqueeze(1).unsqueeze(2)  # B,1,1,N
        combined_mask = adj_mask * key_mask
        scores = scores.masked_fill(combined_mask == 0, -1e9)

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)  # B, heads, N, head_dim
        out = out.transpose(1, 2).contiguous().view(B, N, H)
        return self.out(out)

# 用BERT编码列名的语义特征
class SchemaEncoder(nn.Module):
    def __init__(self, hidden_size: int, num_layers: int, num_heads: int):
        super().__init__()
        self.bert = AutoModel.from_pretrained(MODEL_NAME, local_files_only=True)
        self.layers = nn.ModuleList([
            RelationAwareGraphLayer(hidden_size, num_heads) for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(DROPOUT)
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, column_ids, column_attn_mask, column_mask, adj_matrix):
        B, N, L = column_ids.shape
        inputs = column_ids.view(B * N, L)
        attn_mask = column_attn_mask.view(B * N, L)
        outputs = self.bert(input_ids=inputs, attention_mask=attn_mask)
        cls_embeds = outputs.last_hidden_state[:, 0, :].view(B, N, -1)

        x = cls_embeds
        for layer in self.layers:
            residual = x
            x = self.layer_norm(x + self.dropout(layer(x, adj_matrix, column_mask)))
        return x

# 基于RAT-SQL + GNN的Text-to-SQL模型
class RATSQLGNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.question_encoder = AutoModel.from_pretrained(MODEL_NAME, local_files_only=True)
        self.schema_encoder = SchemaEncoder(HIDDEN_SIZE, GRAPH_LAYERS, GRAPH_HEADS)

        self.agg_classifier = nn.Linear(HIDDEN_SIZE, len(AGG_OPS))
        self.select_projection = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.cond_count_classifier = nn.Linear(HIDDEN_SIZE, MAX_CONDS + 1)

        self.cond_slot_linear = nn.Linear(HIDDEN_SIZE, MAX_CONDS * HIDDEN_SIZE)
        self.cond_column_temperature = math.sqrt(HIDDEN_SIZE)
        self.cond_op_classifier = nn.Linear(HIDDEN_SIZE, len(COND_OPS))

        self.value_start_proj = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.value_end_proj = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)

        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, batch):
        question_outputs = self.question_encoder(
            input_ids=batch["question_ids"].to(DEVICE),
            attention_mask=batch["question_mask"].to(DEVICE)
        )
        question_repr = question_outputs.last_hidden_state  # B, L, H
        cls_repr = question_repr[:, 0, :]  # B, H

        schema_repr = self.schema_encoder(
            batch["column_ids"].to(DEVICE),
            batch["column_attn_mask"].to(DEVICE),
            batch["column_mask"].to(DEVICE),
            batch["adj_matrix"].to(DEVICE)
        )  # B, N, H

        agg_logits = self.agg_classifier(cls_repr)
        select_context = self.select_projection(schema_repr)  # B,N,H
        select_logits = torch.bmm(select_context, cls_repr.unsqueeze(-1)).squeeze(-1)

        cond_slots = self.cond_slot_linear(cls_repr).view(-1, MAX_CONDS, HIDDEN_SIZE)  # B, C, H
        schema_transpose = schema_repr.transpose(1, 2)
        cond_column_logits = torch.matmul(
            cond_slots, schema_transpose
        ) / self.cond_column_temperature  # B, C, N

        cond_op_logits = self.cond_op_classifier(cond_slots)  # B, C, |ops|

        value_query_start = self.value_start_proj(cond_slots)  # B,C,H
        value_query_end = self.value_end_proj(cond_slots)      # B,C,H
        question_transpose = question_repr.transpose(1, 2)     # B,H,L
        value_start_logits = torch.matmul(value_query_start, question_transpose)  # B,C,L
        value_end_logits = torch.matmul(value_query_end, question_transpose)      # B,C,L

        cond_count_logits = self.cond_count_classifier(cls_repr)

        return {
            "agg_logits": agg_logits,
            "select_logits": select_logits,
            "cond_column_logits": cond_column_logits,
            "cond_op_logits": cond_op_logits,
            "value_start_logits": value_start_logits,
            "value_end_logits": value_end_logits,
            "cond_count_logits": cond_count_logits
        }

# 计算模型总损失
def compute_loss(outputs, batch):
    agg_loss = nn.CrossEntropyLoss()(outputs["agg_logits"], batch["agg_label"].to(DEVICE))
    select_loss = nn.CrossEntropyLoss()(outputs["select_logits"], batch["select_label"].to(DEVICE))
    cond_count_loss = nn.CrossEntropyLoss()(outputs["cond_count_logits"], batch["cond_count"].to(DEVICE))

    cond_column_logits = outputs["cond_column_logits"]
    cond_column_labels = batch["cond_column_labels"].to(DEVICE)  # B,C
    cond_mask = batch["cond_mask"].to(DEVICE)  # B,C

    column_loss = 0.0
    op_loss = 0.0
    value_loss = 0.0
    total_slots = cond_mask.sum() + 1e-8

    for slot in range(MAX_CONDS):
        slot_mask = cond_mask[:, slot]
        if slot_mask.sum() == 0:
            continue
        active_idx = slot_mask.nonzero(as_tuple=True)[0]
        column_logits_slot = cond_column_logits[active_idx, slot, :]
        column_labels_slot = cond_column_labels[active_idx, slot]
        column_loss += nn.CrossEntropyLoss()(column_logits_slot, column_labels_slot)

        op_logits_slot = outputs["cond_op_logits"][active_idx, slot, :]
        op_labels_slot = batch["cond_op_labels"].to(DEVICE)[active_idx, slot]
        op_loss += nn.CrossEntropyLoss()(op_logits_slot, op_labels_slot)

        start_logits_slot = outputs["value_start_logits"][active_idx, slot, :]
        end_logits_slot = outputs["value_end_logits"][active_idx, slot, :]
        start_labels_slot = batch["value_start"].to(DEVICE)[active_idx, slot]
        end_labels_slot = batch["value_end"].to(DEVICE)[active_idx, slot]
        value_loss += nn.CrossEntropyLoss()(start_logits_slot, start_labels_slot)
        value_loss += nn.CrossEntropyLoss()(end_logits_slot, end_labels_slot)

    if total_slots > 0:
        column_loss /= total_slots
        op_loss /= total_slots
        value_loss /= total_slots

    total_loss = agg_loss + select_loss + cond_count_loss + column_loss + op_loss + value_loss
    return total_loss, {
        "agg": agg_loss.item(),
        "select": select_loss.item(),
        "cond_count": cond_count_loss.item(),
        "cond_column": column_loss.item() if total_slots > 0 else 0.0,
        "cond_op": op_loss.item() if total_slots > 0 else 0.0,
        "value": value_loss.item() if total_slots > 0 else 0.0
    }

# 单轮训练函数
def train_epoch(model, dataloader, optimizer):
    model.train()
    running_loss = 0.0
    for batch in tqdm(dataloader, desc="训练中"):
        optimizer.zero_grad()
        outputs = model({k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v for k, v in batch.items()})
        loss, _ = compute_loss(outputs, batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        running_loss += loss.item() * batch["question_ids"].size(0)
    return running_loss / len(dataloader.dataset)

# 验证函数
def evaluate(model, dataloader):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="验证中"):
            outputs = model({k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v for k, v in batch.items()})
            loss, _ = compute_loss(outputs, batch)
            total_loss += loss.item() * batch["question_ids"].size(0)
    return total_loss / len(dataloader.dataset)

# SQL解码函数：将模型输出的预测结果转换为标准SQL字符串
def decode_sql(batch, outputs, tokenizer):
    decoded_sql = []
    agg_preds = outputs["agg_logits"].argmax(dim=-1).cpu().tolist()
    select_preds = outputs["select_logits"].argmax(dim=-1).cpu().tolist()
    cond_count_preds = outputs["cond_count_logits"].argmax(dim=-1).cpu().tolist()
    cond_column_preds = outputs["cond_column_logits"].argmax(dim=-1).cpu()  # B,C
    cond_op_preds = outputs["cond_op_logits"].argmax(dim=-1).cpu()
    value_start_preds = outputs["value_start_logits"].argmax(dim=-1).cpu()
    value_end_preds = outputs["value_end_logits"].argmax(dim=-1).cpu()

    for i in range(len(agg_preds)):
        agg_idx = agg_preds[i]
        agg = AGG_OPS[agg_idx]
        columns = batch["schema_columns"][i]
        table_name = batch["table_name"][i]
        select_col = columns[min(select_preds[i], len(columns) - 1)]
        select_expr = f"{agg}({select_col})" if agg != "none" else select_col

        conds_sql = []
        cond_num = min(cond_count_preds[i], MAX_CONDS)
        question_ids = batch["question_ids"][i].tolist()
        for slot in range(cond_num):
            col_idx = cond_column_preds[i, slot].item()
            op_idx = cond_op_preds[i, slot].item()
            if col_idx >= len(columns):
                continue
            col_name = columns[col_idx]
            value_tokens = question_ids[value_start_preds[i, slot]:value_end_preds[i, slot] + 1]
            value_text = tokenizer.decode(value_tokens).strip()
            if value_text == "":
                value_text = "<value>"
            if not value_text.replace(".", "", 1).isdigit():
                value_text = f"'{value_text}'"
            conds_sql.append(f"{col_name} {COND_OPS[op_idx]} {value_text}")

        where_clause = ""
        if conds_sql:
            where_clause = " where " + " and ".join(conds_sql)

        sql_text = f"select {select_expr} from {table_name}{where_clause}"
        decoded_sql.append(sql_text)
    return decoded_sql

def main():
    preprocess_wikisql()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)

    train_dataset = WikiSQLGraphDataset(PROCESSED_TRAIN_PATH, tokenizer)
    dev_dataset = WikiSQLGraphDataset(PROCESSED_DEV_PATH, tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    dev_loader = DataLoader(dev_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    model = RATSQLGNN().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_dev = float("inf")
    patience = 3
    wait = 0

    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}")
        train_loss = train_epoch(model, train_loader, optimizer)
        dev_loss = evaluate(model, dev_loader)
        print(f"训练损失: {train_loss:.4f} | 验证损失: {dev_loss:.4f}")

        if dev_loss < best_dev:
            best_dev = dev_loss
            wait = 0
            torch.save(model.state_dict(), "gnn_nl2sql.pth")
            print("保存模型 -> gnn_nl2sql.pth")
        else:
            wait += 1
            if wait >= patience:
                print("触发早停")
                break

    model.load_state_dict(torch.load("gnn_nl2sql.pth", map_location=DEVICE))
    model.eval()

    with torch.no_grad():
        sample_batch = next(iter(dev_loader))
        outputs = model({k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v for k, v in sample_batch.items()})
        decoded_sql = decode_sql(sample_batch, outputs, tokenizer)
        for idx, sql in enumerate(decoded_sql[:5]):
            print(f"\n样本 {idx + 1}：")
            print("问题：", sample_batch["question_text"][idx])
            print("预测 SQL：", sql)

if __name__ == "__main__":
    main()



