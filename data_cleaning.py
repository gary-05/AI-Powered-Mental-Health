import pandas as pd
import re

# Use the correct path to your downloaded file
input_file = r"D:\VS Code\Mental_Health_Chatbot\Mental_Health_FAQ.csv"
output_file = r"D:\VS Code\Mental_Health_Chatbot\Mental_Health_FAQ.csv"

def clean_text(text):
    if pd.isnull(text):
        return ""
    # Remove all non-ASCII characters
    return re.sub(r'[^\x00-\x7F]+', '', str(text))

# Read the file
df = pd.read_csv(input_file)

# Clean both columns
df['Questions'] = df['Questions'].apply(clean_text)
df['Answers'] = df['Answers'].apply(clean_text)

# Save to a new CSV
df.to_csv(output_file, index=False)

print("Cleaning complete! Cleaned file saved as:", output_file)
