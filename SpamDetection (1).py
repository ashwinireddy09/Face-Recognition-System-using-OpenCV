from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
import pandas as pd
import streamlit as st

# Load data
data = pd.read_csv(r"c:\Users\Ashwini Reddy\Downloads\spam.csv")

data.drop_duplicates(inplace=True)
data['Category'] = data['Category'].replace(['ham','spam'],['Not Spam','Spam'])

# Split features and labels
mess = data['Message']
cat = data['Category']

(mess_train, mess_test, cat_train, cat_test) = train_test_split(mess, cat, test_size=0.2)

# Vectorization
cv = CountVectorizer(stop_words='english')
features = cv.fit_transform(mess_train)  


# Creating model
model = MultinomialNB()                        
model.fit(features, cat_train)     # Train our model

# Test our model
features_test =  cv.transform(mess_test)
print(model.score(features_test, cat_test))

# Predict Data

message = cv.transform(['Congratulations, you won a lottery']).toarray()
result = model.predict(message)
# print(model.score(features_test, cat_test))

# web application
def predict(message):
    input_message = cv.transform([message]).toarray()
    result = model.predict(input_message)
    return result

st.header('Spam Detection')

input_mess = st.text_input('Enter Message Here')

if st.button('Validate'):
    output = predict(input_mess)
    st.write("Prediction:", output[0])


