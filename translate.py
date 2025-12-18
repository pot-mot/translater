from transformers import EncoderDecoderModel
import torch
import json


# 翻译函数
def translate(model, sentence, src_vocab, tgt_vocab_inv, device, max_length=50):
    model.eval()
    tokens = list(sentence.strip())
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


if __name__ == "__main__":
    device = torch.device("cpu")
    model = EncoderDecoderModel.from_pretrained('./translation_model')

    with open('./translation_model/ch_vocab.json', 'r', encoding='utf-8') as f:
        ch_vocab: dict[str, int] = json.load(f)

    with open('./translation_model/en_vocab.json', 'r', encoding='utf-8') as f:
        en_vocab: dict[str, int] = json.load(f)

    ch_vocab_inv = {v: k for k, v in ch_vocab.items()}
    en_vocab_inv = {v: k for k, v in en_vocab.items()}
    while True:
        sent = input("请输入中文句子：")
        if sent == 'q':
            break
        translation = translate(model, sent, ch_vocab, en_vocab_inv, device)
        print(f"中文: {sent}")
        print(f"翻译: {translation}\n")
