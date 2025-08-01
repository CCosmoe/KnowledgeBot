from flask import Flask, request, render_template, jsonify
import ITS_Chatbot  # Import the chatbot file
import os

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/query', methods=['POST'])
def query():
    user_query = request.form.get('query')
    if user_query:
        response = ITS_Chatbot.main(user_query)  # Call main function to process the query
        return jsonify({'response': response})
    return jsonify({'response': 'No query received'})

if __name__ == '__main__':
    app.run(debug=True)