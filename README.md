# Sentiment Analysis 
## Models
- SimpleRNN
- LSTM
- DistilBERT

## Results

| Model | Accuracy |
|---|---:|
| SimpleRNN | 72.53% |
| LSTM | 81.16% |
| DistilBERT | 91.70% |

**Best Model:** DistilBERT.

## App
<img width="1359" height="627" alt="image" src="https://github.com/user-attachments/assets/c0e749ac-7093-43f8-bde2-647015d9b2b9" />



## Conclusion

In this project, we developed a Sentiment Analysis system using SimpleRNN, LSTM, and DistilBERT models.
The LSTM model  accuracy of 81.16%, outperforming the SimpleRNN model, which achieved 72.53%.
LSTM performs better than SimpleRNN because it uses gates to remember important information and forget irrelevant information, helping it handle long-term dependencies.
BERT and DistilBERT can understand context better than LSTM because they use the Transformer architecture and self-attention mechanisms. These mechanisms allow the model to consider relationships between words across the entire sentence.
