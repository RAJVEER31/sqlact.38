import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
Titanic = pd.read_csv(r"Titanic Dataset.csv")
Titanic.head()
Titanic.shape
Titanic.isnull().sum()
sns.heatmap(Titanic.isnull(), cmap="spring")
Titanic.head()
Titanic.drop("Cabin", axis=1, inplace=True)
Titanic.head()
Titanic.dropna(inplace=True)
sns.heatmap(Titanic.isnull(), cbar=False)
Titanic.isnull().sum()
pd.get_dummies(Titanic["Gender"]).head()
sex = pd.get_dummies(Titanic["Gender"], drop_first=True)
sex.head(4)
pd.get_dummies(Titanic["Embarked"]).head(4)
embarked = pd.get_dummies(Titanic["Embarked"], drop_first=True)
pclass = pd.get_dummies(Titanic["Pclass"], drop_first=True)
pclass.head(4)
Titanic = pd.concat([Titanic, sex, embarked, pclass], axis=1)
Titanic.head()
print(Titanic.columns)
print("The shape of the dataset before dropping the columns: ", Titanic.shape)
print("The shape of the dataset after dropping the columns: ", Titanic.drop(["Gender", "Embarked", "Pclass"], axis=1).shape)