from flask import Flask, render_template, request
from summarization import summarize
from QA import answer_question
import logging

app = Flask(__name__)

# Set up logging to capture debug output
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    summary = ""
    answer = ""
    question = ""
    text = ""

    if request.method == "POST":
        text = request.form.get("text", "").strip()
        question = request.form.get("question", "").strip()

        logger.debug(f"Received text length: {len(text)} characters")
        logger.debug(f"Received question: '{question}'")

        if text:
            try:
                summary = summarize(text)  
                logger.debug(f"Generated summary length: {len(summary)} characters")
            except Exception as e:
                logger.error(f"Error in summarization: {str(e)}")
                summary = "Error generating summary"

        if question and text:
            try:
                logger.debug("Calling answer_question function...")
                logger.debug(f"Text sample: {text[:100]}...")
                logger.debug(f"Question: {question}")
                
                answer = answer_question(question, text)
                
                logger.debug(f"Final answer received: '{answer}'")
                
            except Exception as e:
                logger.error(f"Error in QA: {str(e)}")
                answer = f"Error processing question: {str(e)}"

    return render_template("index.html", summary=summary, answer=answer, question=question, text=text)

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)