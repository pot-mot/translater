import json

from nltk.translate.bleu_score import corpus_bleu
import torch
from torch.utils.data import DataLoader
from transformers import EncoderDecoderModel

from train import TranslationDataset


def evaluate(model, dataloader, device, tgt_vocab_inv):
    """
    评估模型性能，返回平均 Loss 和 BLEU-4 分数
    """
    model.eval()  # 切换到评估模式
    total_loss = 0
    references = []  # 真实参考译文
    hypotheses = []  # 模型生成的译文

    # 这里的 max_length 与数据处理时保持一致
    max_length = 50

    with torch.no_grad():
        for batch in dataloader:
            # 1. 计算 Loss
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += outputs.loss.item()

            # 2. 生成翻译用于计算 BLEU
            # 注意：为了速度，这里通常不使用 beam search 或者使用较小的 num_beams
            generated_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=max_length,
                decoder_start_token_id=1,  # <sos>
                pad_token_id=0,
                eos_token_id=2,
                num_beams=1,  # 评估时为了速度通常设为1，如果显存足够可设为3-5
            )

            # 3. 解码生成的 ID 和 标签 ID 为文本列表
            # 标签处理：移除 -100 (如果有) 和 padding/eos/sos
            decoded_preds = generated_ids.cpu().numpy()
            decoded_labels = labels.cpu().numpy()

            for pred, label in zip(decoded_preds, decoded_labels):
                # 将 ID 转回单词，忽略特殊字符
                pred_tokens = [tgt_vocab_inv.get(idx, '<unk>') for idx in pred if idx not in [0, 1, 2]]
                label_tokens = [tgt_vocab_inv.get(idx, '<unk>') for idx in label if idx not in [0, 1, 2]]

                hypotheses.append(pred_tokens)
                references.append([label_tokens])  # BLEU 需要 reference 是列表的列表（因为可以有多考译文）

    avg_loss = total_loss / len(dataloader)

    # 计算 BLEU 分数 (BLEU-4)
    # 如果生成的句子很短，BLEU-4 可能会很低，可以根据需要改用 weights=(1, 0, 0, 0) 计算 BLEU-1
    try:
        bleu_score = corpus_bleu(references, hypotheses) * 100
    except ZeroDivisionError:
        bleu_score = 0.0

    return avg_loss, bleu_score


# 数据整理函数
def collate_fn(batch):
    input_ids = [item['input_ids'] for item in batch]
    labels = [item['labels'] for item in batch]

    input_ids = torch.nn.utils.rnn.pad_sequence(
        input_ids, batch_first=True, padding_value=0)
    labels = torch.nn.utils.rnn.pad_sequence(
        labels, batch_first=True, padding_value=0)

    return {
        'input_ids': input_ids,
        'labels': labels,
        'attention_mask': (input_ids != 0).long()
    }


if __name__ == "__main__":
    # 配置参数
    device = torch.device("cpu")
    BATCH_SIZE = 32
    EPOCHS = 5

    model = EncoderDecoderModel.from_pretrained('./translation_model')

    # 加载词汇表
    with open('./vocab/ch_vocab.json', 'r', encoding='utf-8') as f:
        ch_vocab: dict[str, int] = json.load(f)
    with open('./vocab/en_vocab.json', 'r', encoding='utf-8') as f:
        en_vocab: dict[str, int] = json.load(f)
    with open('./sentences/ch_sentences.json', 'r', encoding='utf-8') as f:
        ch_sentences: list[list[str]] = json.load(f)
    with open('./sentences/en_sentences.json', 'r', encoding='utf-8') as f:
        en_sentences: list[list[str]] = json.load(f)

    dataset = TranslationDataset(ch_sentences, en_sentences, ch_vocab, en_vocab)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=collate_fn)

    en_vocab_inv = {v: k for k, v in en_vocab.items()}
    avg_loss, bleu_score = evaluate(model, dataloader, device, en_vocab_inv)
    print(f"Average Loss: {avg_loss:.4f}, BLEU-4 Score: {bleu_score:.2f}")

#
# 计算验证集 Loss：检查模型是否过拟合。
# 计算 BLEU 分数：对比模型生成的翻译和真实标签的相似度。

# 1. BLEU-4 Score: 31.59 —— 这是一个很棒的分数
# BLEU（Bilingual Evaluation Understudy）的分数范围是 0 到 100。在机器翻译（特别是中英翻译）领域，分数的通常含义如下：
# < 10 分：几乎不可用，翻译完全不通顺。
# 10-20 分：能抓取关键词，但语法混乱，很难理解。
# 20-30 分：基本可理解。虽然有明显的语法错误，但核心意思通常是对的。
# 30-40 分（你在这里）：质量良好。翻译是连贯的，大部分时候语法正确，能够被母语人士理解。这是许多商业翻译系统的基准线。
# 40-50 分：高质量。通常是 Google Translate 等顶级大模型在特定领域的表现。
# > 60 分：通常意味着过拟合（模型背下了答案）或者测试集和训练集太相似。
# 结论：你的模型达到了 31.59，意味着它不仅仅是在猜词，而是已经学会了中英文之间的语法结构转换（例如把中文的“动词在后”调整为英文语序）。
#
# 2. Average Loss: 0.8222 —— 模型非常“自信”
# CrossEntropyLoss（交叉熵损失）衡量的是模型预测的概率分布与真实词汇的差距。
# 数值含义：Loss 越低越好。0.82 的 Loss 意味着模型对它预测的下一个词有较高的置信度。
# 对比：
# 刚开始训练时，Loss 可能在 5.0 - 9.0 之间。
# 收敛良好的模型通常 Loss 会降到 2.0 以下。
# 降到 1.0 以下（如你的 0.82）说明模型对训练数据（或验证数据）的拟合程度非常高。