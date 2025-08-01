from flask import Blueprint, render_template, request, jsonify
import ITS_Chatbot

views = Blueprint(__name__, 'views')

@views.route('/')
def index():
    return render_template('index.html')

# Route to handle form submission and return JSON data
@views.route('/', methods=['POST'])
def submit():
    user_query = request.form['user_query']  # Get user input from form
    # Create a dictionary with the data
    response_data = {'user_query': f'{user_query}', 'status': 'success'}
    # Return the response data as JSON
    
    #run the code here
    # user's query stored in json format in response_data
    chatGPT_response = ITS_Chatbot.main(response_data["user_query"])
    # run code here
    # return page with chatGPT response
    return render_template('index.html', chatGPT_response)