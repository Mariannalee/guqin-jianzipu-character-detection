# 古琴減字譜四元素字切割

從掃描的古琴譜 PDF 切出每一個減字譜字，再用 ResNet18 挑出「四元素字」：左上（指法）、右上（徽位）、包圍符號、弦數四個位置都有東西的字。

![流程總覽](docs/images/圖1_流程總覽.png)

![判定四元素](docs/images/圖8_判定四元素.png)

## 結果

| | 頁數 | 字框數 | 四元素字 |
|---|---:|---:|---:|
| 《琴曲集成》第一冊（6 部譜） | 316 | 172,009 | 30,779 |
| 《琴曲集成》第三冊（4 部譜） | 371 | 165,769 | 43,666 |

在第三冊的人工標註測試集上，用第三冊重訓的模型，四元素精確率是 86.7%，召回率是 90.6%。

## 做法

1. **切字**：依墨跡的分布找譜框、找欄、在欄內找字與字之間的空白。PP-OCRv5 字框偵測模型的框只當輔助提示。
2. **判定**：5 個 ResNet18 的機率取平均，把每張字分成「四元素／含氵五元素／其他」三類，各冊再用自己的標註微調。

![欄內切字](docs/images/圖4_欄內切字.png)

## 使用

```bash
pip install -r requirements.txt
python download_models.py        # 從 Releases 下載模型到 models/

# 切字需要 PaddleOCR 原始碼：git clone https://github.com/PaddlePaddle/PaddleOCR.git ../PaddleOCR
python src/切割整本PDF.py --pdf 琴曲集成第一冊.pdf --pages 170-241 --tag 神奇秘譜 \
    --paddleocr ../PaddleOCR --work output/第一冊/_暫存
python src/判定四元素.py --work output/第一冊/_暫存 --out output/第一冊
```

repo 不包含琴譜 PDF 和字圖。

## 限制

- 字上下緊貼的譜容易切錯（部分譜達 30～44%）。
- 帶「氵」的五元素字可能混進四元素。
- 第一冊的標註是 AI（Claude）判讀的，第三冊測試集是人工標註。

詳細說明見 [第一冊切割流程說明](docs/第一冊切割流程說明.md)、[第三冊說明](docs/第三冊說明.md)。
