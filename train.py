import re

import json
import jieba
import zhconv
import torch
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from transformers import EncoderDecoderModel, BertConfig, BertModel, BertLMHeadModel


def ch_lines_to_sentences(lines: list[str]) -> list[list[str]]:
    sentences: list[list[str]] = []
    for line in lines:
        line = line.strip()
        line = zhconv.convert(line.strip(), 'zh-hans')  # 将输入文本转换为简体中文
        sentences.append(list(jieba.cut(line)))
    return sentences


def en_lines_to_sentences(lines: list[str]) -> list[list[str]]:
    sentences: list[list[str]] = []
    for line in lines:
        line = line.strip()
        sentences.append(re.findall(r"[\w']+|[^a-zA-Z\s]", line.lower()))
    return sentences


# 数据预处理和词汇表构建
def build_vocab_ch_sim(sentences: list[list[str]], min_freq=1) -> dict[str, int]:
    vocab = {'<pad>': 0, '<sos>': 1, '<eos>': 2, '<unk>': 3}
    word_counts = {}
    for tokens in sentences:
        for token in tokens:
            word_counts[token] = word_counts.get(token, 0) + 1

    idx = 4
    for word, count in word_counts.items():
        if count >= min_freq and word not in vocab:
            vocab[word] = idx
            idx += 1
    return vocab


def build_vocab_en(sentences: list[list[str]], min_freq=1) -> dict[str, int]:
    vocab = {'<pad>': 0, '<sos>': 1, '<eos>': 2, '<unk>': 3}
    word_counts = {}
    for tokens in sentences:
        for token in tokens:
            word_counts[token] = word_counts.get(token, 0) + 1

    idx = 4
    for word, count in word_counts.items():
        if count >= min_freq and word not in vocab:
            vocab[word] = idx
            idx += 1
    return vocab


# 数据集类
class TranslationDataset(Dataset):
    def __init__(self, src_sentences: list[list[str]], tgt_sentences: list[list[str]], src_vocab, tgt_vocab, max_len=50):
        self.src_sentences = src_sentences
        self.tgt_sentences = tgt_sentences
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.src_sentences)

    def __getitem__(self, idx):
        # 处理源语言
        src_tokens = self.src_sentences[idx][:self.max_len]
        src_ids = [self.src_vocab.get(t, 3) for t in src_tokens]
        src_ids = [1] + src_ids + [2]  # 添加<sos>和<eos>

        # 处理目标语言
        tgt_tokens = self.tgt_sentences[idx][:self.max_len]
        tgt_ids = [self.tgt_vocab.get(t, 3) for t in tgt_tokens]
        tgt_ids = [1] + tgt_ids + [2]

        return {
            'input_ids': torch.tensor(src_ids, dtype=torch.long),
            'labels': torch.tensor(tgt_ids, dtype=torch.long)
        }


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


# 初始化Transformer模型
def build_model(src_vocab_size, tgt_vocab_size, device):
    # 初始化编码器配置
    encoder_config = BertConfig(
        vocab_size=src_vocab_size,
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=8,
        intermediate_size=512,
        hidden_dropout_prob=0.3,
        attention_probs_dropout_prob=0.3
    )

    # 初始化解码器配置
    decoder_config = BertConfig(
        vocab_size=tgt_vocab_size,
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=8,
        intermediate_size=512,
        hidden_dropout_prob=0.3,
        attention_probs_dropout_prob=0.3,
        is_decoder=True,
        add_cross_attention=True
    )

    # 创建实际模型实例
    encoder = BertModel(encoder_config)
    decoder = BertLMHeadModel(decoder_config)

    # 组装Encoder-Decoder结构
    model = EncoderDecoderModel(encoder=encoder, decoder=decoder)

    # 关键修复：设置解码器起始标记
    model.config.decoder_start_token_id = 1  # 对应<sos>的ID
    model.config.pad_token_id = 0  # 确保pad token设置正确
    model.config.eos_token_id = 2  # 确保eos token设置正确

    # 初始化权重并转移设备
    model.init_weights()
    return model.to(device)


# 训练函数
def train(model, dataloader, optimizer, device, epochs=10):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch in dataloader:
            inputs = {
                'input_ids': batch['input_ids'].to(device),
                'attention_mask': batch['attention_mask'].to(device),
                'labels': batch['labels'].to(device)
            }

            optimizer.zero_grad()
            outputs = model(**inputs)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch + 1} | Loss: {total_loss / len(dataloader):.4f}")


# 翻译函数
def translate(model, sentence, src_vocab, tgt_vocab_inv, device, max_length=50):
    model.eval()
    tokens = jieba.cut(sentence.strip())
    src_ids = [src_vocab.get(t, 3) for t in tokens]
    src_ids = [1] + src_ids + [2]
    input_tensor = torch.tensor(src_ids).unsqueeze(0).to(device)  # Add batch dimension

    generated = model.generate(
        input_ids=input_tensor,
        max_length=max_length,
        decoder_start_token_id=1,  # <sos>
        eos_token_id=2,  # <eos>
        pad_token_id=0,  # <pad>
        num_beams=5,
        early_stopping=True
    )

    output_ids = generated[0].cpu().numpy()
    translated = [tgt_vocab_inv.get(idx, '<unk>') for idx in output_ids if idx not in [0, 1, 2]]
    return ' '.join(translated) if len(src_vocab) > 5000 else ' '.join(translated)


# 主程序
if __name__ == "__main__":
    # 配置参数
    device = torch.device("cpu")
    BATCH_SIZE = 32
    EPOCHS = 5

    # ch_lines: list[str] = []
    # en_lines: list[str] = []
    #
    # with open('data.txt', 'r', encoding='utf-8') as f:
    #     lines = f.readlines()
    #
    # pattern = r'^(.*?)\t(.*?)(?:\t|$)'
    #
    # for line in lines:
    #     match = re.match(pattern, line.strip())
    #     if match:
    #         english_line = match.group(1)
    #         chinese_line = match.group(2)
    #         en_lines.append(english_line)
    #         ch_lines.append(chinese_line)
    #
    # ch_sentences = ch_lines_to_sentences(ch_lines)
    # en_sentences = en_lines_to_sentences(en_lines)

    # 构建词汇表
    # ch_vocab: dict[str, int] = build_vocab_ch_sim(ch_sentences)
    # en_vocab: dict[str, int] = build_vocab_en(en_sentences)
    #
    # # 保存源语言和目标语言的词汇表
    # with open('./vocab/ch_vocab.json', 'w', encoding='utf-8') as f:
    #     json.dump(ch_vocab, f, ensure_ascii=False, indent=2)
    # with open('./vocab/en_vocab.json', 'w', encoding='utf-8') as f:
    #     json.dump(en_vocab, f, ensure_ascii=False, indent=2)

    # 加载词汇表
    with open('./vocab/ch_vocab.json', 'r', encoding='utf-8') as f:
        ch_vocab: dict[str, int] = json.load(f)
    with open('./vocab/en_vocab.json', 'r', encoding='utf-8') as f:
        en_vocab: dict[str, int] = json.load(f)
    with open('./sentences/ch_sentences.json', 'r', encoding='utf-8') as f:
        ch_sentences: list[list[str]] = json.load(f)
    with open('./sentences/en_sentences.json', 'r', encoding='utf-8') as f:
        en_sentences: list[list[str]] = json.load(f)

    # 准备数据集
    dataset = TranslationDataset(ch_sentences, en_sentences, ch_vocab, en_vocab)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=collate_fn)

    torch.set_num_threads(24)

    # 初始化模型
    model = build_model(len(ch_vocab), len(en_vocab), device)
    # model = EncoderDecoderModel.from_pretrained('./translation_model_7')
    # 加载模型
    optimizer = AdamW(model.parameters(), lr=5e-4)

    # 训练模型
    train(model, dataloader, optimizer, device, epochs=EPOCHS)

    # 保存训练好的模型
    model.save_pretrained('./translation_model_8')

    # 测试翻译
    test_sentences = [
        "你好，世界！",
        "今天天气真好",
        "人工智能改变世界"
    ]

    ch_vocab_inv = {v: k for k, v in ch_vocab.items()}
    en_vocab_inv = {v: k for k, v in en_vocab.items()}
    for sent in test_sentences:
        translation = translate(model, sent, ch_vocab, en_vocab_inv, device)
        print(f"中文: {sent}")
        print(f"翻译: {translation}\n")
