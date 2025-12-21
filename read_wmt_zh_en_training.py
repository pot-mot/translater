import json

if __name__ == "__main__":
    ch_sentences: list[list[str]] = []
    en_sentences: list[list[str]] = []

    ch_vocab: dict[str, int] = {'<pad>': 0, '<sos>': 1, '<eos>': 2, '<unk>': 3}
    ch_vocab_idx: int = 3
    en_vocab: dict[str, int] = {'<pad>': 0, '<sos>': 1, '<eos>': 2, '<unk>': 3}
    en_vocab_idx: int = 3

    # with open('./vocab/ch_vocab.json', 'r', encoding='utf-8') as f:
    #     ch_vocab: dict[str, int] = json.load(f)
    #     ch_vocab_idx: int = max(ch_vocab.values())
    #
    # with open('./vocab/en_vocab.json', 'r', encoding='utf-8') as f:
    #     en_vocab: dict[str, int] = json.load(f)
    #     en_vocab_idx: int = max(en_vocab.values())

    with open('wmt_zh_en_training_corpus.csv', 'r', encoding='utf-8') as f:
        max_lines = 100000  # 设置最大处理行数
        line_count = 0   # 初始化行计数器

        while line_count < max_lines:
            line_count += 1
            line = f.readline()
            if not line:  # 文件读取完毕
                print("文件已读取完毕")
                break

                # 根据第一个逗号分割中文和英文部分
            parts = line.split(',', 1)
            if len(parts) == 2:
                chinese_text = parts[0].strip()
                english_text = parts[1].strip()

                # 对中文和英文分别进行分词
                chinese_words = chinese_text.split()
                ch_sentences.append(chinese_words)
                english_words = english_text.split()
                en_sentences.append(english_words)

                # print("中文分词结果:", chinese_words)
                # print("英文分词结果:", english_words)

                for word in chinese_words:
                    if word not in ch_vocab:
                        ch_vocab_idx += 1
                        ch_vocab[word] = ch_vocab_idx
                for word in english_words:
                    if word not in en_vocab:
                        en_vocab_idx += 1
                        en_vocab[word] = en_vocab_idx
            else:
                print("数据格式不正确:", line)

    # 保存源语言和目标语言的词汇表
    with open('./vocab/ch_vocab.json', 'w', encoding='utf-8') as f:
        json.dump(ch_vocab, f, ensure_ascii=False, indent=2)
    with open('./vocab/en_vocab.json', 'w', encoding='utf-8') as f:
        json.dump(en_vocab, f, ensure_ascii=False, indent=2)
    with open('./sentences/ch_sentences.json', 'w', encoding='utf-8') as f:
        json.dump(ch_sentences, f, ensure_ascii=False, indent=2)
    with open('./sentences/en_sentences.json', 'w', encoding='utf-8') as f:
        json.dump(en_sentences, f, ensure_ascii=False, indent=2)

