import pandas as pd
from sklearn.neighbors import NearestNeighbors

# Sample dataset
data = {
    'Donor_ID': ['D001', 'D002'],
    'Budget': [100, 200],
    'Preference': ['Education', 'Healthcare'],
    'Charity_Name': ['EduFund', 'HealthAid'],
    'Impact_Score': [8.5, 9.0],
    'Transparency': [90, 85]
}
df = pd.DataFrame(data)

# Recommendation function
def recommend_charity(budget, preference):
    filtered_df = df[df['Budget'] >= budget]
    if preference:
        filtered_df = filtered_df[filtered_df['Preference'] == preference]
    
    if filtered_df.empty:
        return "No suitable charities found."
    
    # Simple KNN for recommendation
    X = filtered_df[['Impact_Score', 'Transparency']]
    nbrs = NearestNeighbors(n_neighbors=1).fit(X)
    distances, indices = nbrs.kneighbors([[8, 90]])  # Example query
    recommended = filtered_df.iloc[indices[0][0]]['Charity_Name']
    return f"Recommended Charity: {recommended}"

# Chatbot simulation
user_input = input("Enter your budget and preference (e.g., 150 Education): ")
budget, pref = user_input.split(maxsplit=1)
print(recommend_charity(int(budget), pref))