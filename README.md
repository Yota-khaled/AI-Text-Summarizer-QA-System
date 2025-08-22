# Text Summarization & Question Answering System

A powerful Flask-based web application that provides text summarization and question answering capabilities using locally hosted Hugging Face transformer models.

## 🌟 Features

- **Text Summarization**: Condense long articles into concise summaries using T5-small model
- **Question Answering**: Ask questions about the provided text and get accurate answers using RoBERTa-base model
- **Local Model Support**: All models run locally - no API calls required
- **Chunk Processing**: Handles long texts through intelligent chunking with overlap
- **Debug Mode**: Detailed logging for troubleshooting and optimization

## 🛠️ Technical Stack

- **Backend**: Flask (Python web framework)
- **ML Models**: 
  - `deepset/roberta-base-squad2` for question answering
  - `t5-small` for text summarization
- **Frontend**: HTML5, Bootstrap 5, CSS3
- **NLP Libraries**: Transformers, Tokenizers from Hugging Face

## 📋 Prerequisites

Before running this application, ensure you have:

- Python 3.7+
- pip (Python package manager)
- Git (for cloning the repository)
- At least 2GB free RAM for model loading

## 📦 Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Yota-khaled/AI-Text-Summarizer-QA-System.git
   cd AI-Text-Summarizer-QA-System
   
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install required packages**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Download models locally** (optional - if you want pre-downloaded models):
   ```bash
   # Create models directory
   mkdir -p local_models
   
   # Download models (example - adjust paths as needed)
   # You need to download these models separately and place them in local_models/
   ```

## 🚀 Quick Start

1. **Activate the virtual environment**:
   ```bash
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. **Run the application**:
   ```bash
   python app.py
   ```

3. **Open your browser** and navigate to:
   ```
   http://localhost:5000
   ```

4. **Start using the application**:
   - Paste your text in the text area
   - Click "Summarize" to generate a summary
   - Ask questions about the text in the question field
   - Click "Get Answer" to receive responses

## 📁 Project Structure

```
text-summarization-qa/
│
├── app.py                 # Main Flask application
├── QA.py                  # Question answering module
├── summarization.py       # Text summarization module
├── requirements.txt       # Python dependencies
│
├── static/
│   └── style.css         # Custom CSS styles
│
├── templates/
│   └── index.html        # Main web interface
│
└── README.md             # This file
```

## 🎯 Usage Examples

### Text Input:
```
The Nile River is the longest river in the world, stretching over 6,600 kilometers. 
It flows through eleven countries including Egypt, Sudan, and Uganda. 
The river has been a vital source of water, transportation, and fertile soil 
for agriculture since ancient times.
```

### Sample Questions & Answers:
- **Question**: "How long is the Nile River?"
  **Answer**: "6,600 kilometers"

- **Question**: "How many countries does the Nile flow through?"
  **Answer**: "eleven"

- **Question**: "What is the Nile River?"
  **Answer**: "the longest river in the world"

## ⚙️ Configuration

### Model Paths:
Update the model paths in the respective files if needed:

- **In `QA.py`**:
  ```python
  local_model_path = r"your_path\deepsetroberta-base-squad2"
  ```

- **In `summarization.py`**:
  ```python
  local_model_path = r"your_path\t5-small"
  ```

### Performance Tuning:
Adjust these parameters in `QA.py` for better performance:

```python
# Chunking settings
max_tokens = 300    # Maximum tokens per chunk
stride = 250        # Overlap between chunks

# Answer confidence
threshold = 0.2    # Minimum confidence score for answers
```

## 🐛 Troubleshooting

### Common Issues:

1. **Model not found error**:
   - Ensure models are downloaded and paths are correct
   - Check if models are in the `local_models` directory

2. **Memory issues**:
   - Reduce chunk size in `QA.py`
   - Close other memory-intensive applications

3. **Slow performance**:
   - Reduce `max_tokens` in chunking function
   - Use smaller models if available

4. **Answers not found**:
   - Lower the `threshold` value in `answer_question()`
   - Check debug logs for chunk processing details

### Debug Mode:
The application includes detailed logging. Check the terminal output for:
- Chunk creation details
- Answer confidence scores
- Processing errors

## 📊 Performance

- **Summarization**: Handles texts up to 5000 words with chunk processing
- **QA Processing**: Processes ~1000 words in 2-3 seconds
- **Memory Usage**: ~1.5GB RAM for both models loaded
- **Response Time**: <5 seconds for typical queries


## 🙏 Acknowledgments

- [Hugging Face](https://huggingface.co/) for the transformer models and libraries
- [Flask](https://flask.palletsprojects.com/) team for the web framework
- Bootstrap for the frontend components

## 📞 Support

If you have any questions or issues:
1. Check the troubleshooting section above
2. Examine the debug logs in your terminal
3. Create an issue in the GitHub repository

---

**Note**: This application requires significant computational resources. For best performance, run on a machine with adequate RAM and processing power.
```