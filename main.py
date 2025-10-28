import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("food_dataset.csv")

le_cuisine = LabelEncoder()
le_type = LabelEncoder()
le_age = LabelEncoder()
le_dish = LabelEncoder()

df["cuisine_code"] = le_cuisine.fit_transform(df["cuisine"])
df["type_code"] = le_type.fit_transform(df["type"])
df["age_code"] = le_age.fit_transform(df["age_group"])

X = df[["cuisine_code", "type_code", "age_code", "spiciness"]]
y = le_dish.fit_transform(df["name"])

clf = DecisionTreeClassifier()
clf.fit(X, y)

def get_age_group(age):
    if age <= 12:
        return "Child"
    elif age <= 19:
        return "Teen"
    elif age <= 59:
        return "Adult"
    else:
        return "Senior"

def main():
    print("Welcome to the Food Recommendation System!")
    name = input("Enter your name: ").strip()
    try:
        age = int(input("Enter your age: ").strip())
        age_group = get_age_group(age)
        print(f"Hi, {name}! You're assigned to the \"{age_group}\" group.")
    except ValueError:
        print("Invalid age, assigning 'Adult'.")
        age_group = "Adult"

    diet_options = list(df["type"].unique())
    cuisine_options = list(df["cuisine"].unique())
    print("Diet Options:", diet_options)
    diet_choice = input("Choose dietary type or leave blank for no preference: ").strip().title()
    diet = diet_choice if diet_choice in diet_options else random.choice(diet_options)

    print("Cuisine Options:", cuisine_options)
    cuisine_input = input("Enter cuisine: ").strip().title()
    cuisine = cuisine_input if cuisine_input in cuisine_options else random.choice(cuisine_options)

    try:
        spiciness_input = input("Enter preferred spiciness level (1=mild, 2=medium, 3=hot): ").strip()
        spiciness = int(spiciness_input) if spiciness_input in ["1", "2", "3"] else random.choice([1, 2, 3])
    except ValueError:
        spiciness = random.choice([1, 2, 3])

    cuisine_code = le_cuisine.transform([cuisine])[0]
    type_code = le_type.transform([diet])[0]
    age_code = le_age.transform([age_group])[0]
    X_input = [[cuisine_code, type_code, age_code, spiciness]]

    y_pred = clf.predict(X_input)[0]
    predicted_dish = le_dish.inverse_transform([y_pred])[0]

    details = df[df["name"] == predicted_dish].iloc[0]
    print(f"\nML Recommended dish for you: {details['name']} ({details['type']})")
    print(f"Cuisine: {details['cuisine']}")
    print(f"Age Group: {details['age_group']} | Spiciness: {details['spiciness']}")
    print(f"Description: {details['desc']}")

if __name__ == "__main__":
    main()