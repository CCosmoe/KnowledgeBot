import math
import numpy as np
import os
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from bs4 import BeautifulSoup
import pickle
from openai import OpenAI

api_key = os.getenv("OPENAI_API_KEY")

client = OpenAI()


def html_to_text_with_formatting(html_content, stop_phrase="Related Articles"):
    soup = BeautifulSoup(html_content, "html.parser")

    # Replace <br> and <hr> with newline characters
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for hr in soup.find_all("hr"):
        hr.replace_with("\n" + "-" * 50 + "\n")

    # Add newlines around <p>, <li>, and headers for readability
    for tag in soup.find_all(["p", "li", "h1", "h2", "h3", "h4", "h5", "h6"]):
        tag.insert_before("\n")
        tag.insert_after("\n")

    # Remove all other tags, leaving only the text
    text_content = soup.get_text()

    # Stop copying text after "Related Articles"
    if stop_phrase in text_content:
        text_content = text_content.split(stop_phrase, 1)[0]

    # Clean up multiple newlines
    text_content = "\n".join(line.strip() for line in text_content.splitlines() if line.strip())

    return text_content


# import anthropic

class Vectorization:

    def calc_tf(self, term, document):
        term_count = 0
        for t in document:
            if t == term:
                term_count += 1
        return term_count / len(document)

    def calc_idf(self, term, documents):
        term_freq = 0
        for doc in documents:
            if term in doc:
                term_freq += 1

        idf = math.log((1 + len(documents)) / (1 + term_freq))
        return idf

    def calc_idf_all(self, documents):
        self.tfidf_model = {}
        unique_terms = set()

        for doc in documents:
            for term in doc:
                unique_terms.add(term)

        self.tfidf_model['terms'] = list(unique_terms)
        self.tfidf_model['idf'] = {}

        for term in self.tfidf_model['terms']:
            self.tfidf_model['idf'][term] = self.calc_idf(term, documents)

    def transform(self, doc):
        tfidf_vector = []

        for term in self.tfidf_model['terms']:
            tf = self.calc_tf(term, doc)
            idf = self.tfidf_model['idf'][term]
            tfidf_vector.append(tf * idf)
        return np.asarray(tfidf_vector)


def preprocess(doc):
    tokens = word_tokenize(doc.lower())
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [token for token in tokens if token not in stop_words]

    stemmer = PorterStemmer()
    stemmed_tokens = [stemmer.stem(token) for token in filtered_tokens]

    return stemmed_tokens


def initialize(path):
    dpath = path + '/CPKB'
    vect = Vectorization()
    docs = []
    doc_names = []
    for file in os.listdir():
        if file.endswith(".html"):
            file_path = os.path.join(dpath, file)

            with open(file_path, 'r', encoding='utf-8') as f:
                soup = BeautifulSoup(f, 'html.parser')
                text = soup.get_text()
                lines = (line.strip() for line in text.splitlines())
                chunks = (phrase.strip() for line in lines for phrase in line.split(" "))
                text = '\n'.join(chunk for chunk in chunks if chunk)
                newdoc = preprocess(text)
                docs.append(newdoc)
                doc_names.append(file)

    vect.calc_idf_all(docs)

    # Transform all documents
    doc_vectors = []
    for doc in docs:
        doc_vectors.append(vect.transform(doc))

    fopen = open(path + '/model', 'wb')
    pickle.dump(vect, fopen)
    fopen.close()

    f2open = open(path + '/docsname', 'wb')
    pickle.dump(doc_names, f2open)
    fopen.close()

    f3open = open(path + '/docvectors', 'wb')
    pickle.dump(doc_vectors, f3open)
    f3open.close()


def main(query):
    # path = "/Users/jithanthyalan/Documents/Senior Project/CPKB"

    p = os.getcwd()
    dpath = p + '/CPKB'

    #update = input("Do you want to update? (Y/N)\n")
    # if update.lower() == 'y' or update.lower() == 'yes':
    # os.chdir(dpath)
    # initialize(p)
    # os.chdir(p)
    file_path = os.path.join(os.getcwd(), 'model')
    if os.path.exists(file_path):
        print("File found!")
    else:
        print("File not found!")
        quit()
    f1 = open(p + '/model', 'rb')
    vect = pickle.load(f1)
    f1.close()

    f3 = open(p + '/docsname', 'rb')
    doc_names = pickle.load(f3)
    f3.close()

    f4 = open(p + '/docvectors', 'rb')
    doc_vectors = pickle.load(f4)
    f4.close()

    # Example query
    while True:
        print()
        #query = input("How can I help you?\n")
        if query.lower() == 'q' or query.lower() == 'quit':
            break

        # "Where do I get a polycard?"
        processed_query = preprocess(query)
        query_vector = vect.transform(processed_query)

        # Compute cosine similarity
        def cosine_similarity(vec1, vec2):
            dot_product = np.dot(vec1, vec2)
            magnitude = np.linalg.norm(vec1) * np.linalg.norm(vec2)
            if not magnitude:
                return 0
            return dot_product / magnitude

        similarities = []
        for i, doc_vector in enumerate(doc_vectors):
            similarity = cosine_similarity(query_vector, doc_vector)
            similarities.append((i, similarity))

        # Sort documents by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)

        most_similar_doc_index = similarities[0][0]
        most_similar_doc_name = doc_names[most_similar_doc_index]
        most_similar_doc_path = os.path.join(dpath, most_similar_doc_name)

        most_similar_doc_index1 = similarities[1][0]
        most_similar_doc_name1 = doc_names[most_similar_doc_index1]
        most_similar_doc_path1 = os.path.join(dpath, most_similar_doc_name1)

        most_similar_doc_index2 = similarities[2][0]
        most_similar_doc_name2 = doc_names[most_similar_doc_index2]
        most_similar_doc_path2 = os.path.join(dpath, most_similar_doc_name2)

        # Extract content of the most similar document
        with open(most_similar_doc_path, 'r', encoding='utf-8') as f:
            soup = BeautifulSoup(f, 'html.parser')
            most_similar_doc_content = soup.get_text()

        # Output the most similar document details and AI response
        print()
        print(f"Most similar document: {most_similar_doc_name}")
        temp = most_similar_doc_path.replace('\\', '/')
        print(f"Link: file://{temp}")
        print(f"Similarity: {similarities[0][1]}\n")

        print()
        print(f"Second most similar document: {most_similar_doc_name1}")
        temp = most_similar_doc_path1.replace('\\', '/')
        print(f"Link: file://{temp}")
        print(f"Similarity: {similarities[1][1]}\n")

        print()
        print(f"Third most similar document: {most_similar_doc_name2}")
        temp = most_similar_doc_path2.replace('\\', '/')
        print(f"Link: file://{temp}")
        print(f"Similarity: {similarities[2][1]}\n")
        # print(f"AI Response:\n{ai_response}")  # Print AI response

        parsed_text = []
        similar_docs = [most_similar_doc_name, most_similar_doc_name1, most_similar_doc_name2]
        for doc in similar_docs:
            with open(os.path.join(dpath, doc), "r", encoding="utf-8") as file:
                html_content = file.read()
            text = html_to_text_with_formatting(html_content)
            parsed_text.append(text)

        completion = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system",
                 "content": f"You are a helpful tech support chatbot for California Polytechnic State University ITS "
                            f"in San Luis Obispo."
                            f"Any question about Cal Poly Pomona should not be answered. "
                            f"Any question about Bronco numbers or IDs should not be answered"
                            f"Do not answer any questions that are unrelated to tech support or Cal Poly"
                            f"Do not tell user to reference other pages in your response for assistance. "
                            f"The location of the Service desk is building 80."
                            f"Service desk is open 8am - 5pm Monday - Friday"
                            f"Phone number is 805-756-7000"
                            f"You are to only use the following information to answer the user's question."
                            f"Do not use outside knowledge"
                            f"{parsed_text[0]} {parsed_text[1]} {parsed_text[2]}"},
                {
                    "role": "user",
                    "content": f"{query}"
                }
            ],
            max_tokens=2000
        )

        print(completion.choices[0].message.content.strip())
        return completion.choices[0].message.content.strip()


if __name__ == "__main__":
    main()
