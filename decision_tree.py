#-------------------------------------------------------------------------
# AUTHOR: Gabriela Moroyoqui
# FILENAME: decision_tree.py
# SPECIFICATION: read dataset from contact_lens.csv, train an ID3 decision tree and plot it
# FOR: CS 4210 - Assignment #1
# TIME SPENT: 1H47M
#-----------------------------------------------------------

from sklearn import tree
import matplotlib.pyplot as plt
import csv

db = []
X = []
Y = []

#plain dictionaries and lists only
age_map          = {'Young': 0, 'Prepresbyopic': 1, 'Presbyopic': 2}
spectacle_map    = {'Myope': 0, 'Hypermetrope': 1}
astigmatism_map  = {'No': 0, 'Yes': 1}
tear_map         = {'Reduced': 0, 'Normal': 1}

#encode classes so that class 0 = yes and class 1 = no
#to match the class_names used in the plot below
class_map        = {'Yes': 0, 'No': 1}

#reading the data in a csv file
with open('contact_lens.csv', 'r', newline='') as csvfile:
    reader = csv.reader(csvfile)
    for i, row in enumerate(reader):
        if i == 0:
            #skip header
            continue
        db.append(row)

#encode features into numbers and add to X
for row in db:
    age_val         = age_map[row[0]]
    spectacle_val   = spectacle_map[row[1]]
    astigmatism_val = astigmatism_map[row[2]]
    tear_val        = tear_map[row[3]]
    X.append([age_val, spectacle_val, astigmatism_val, tear_val])

#encode classes into numbers and add to Y
for row in db:
    Y.append(class_map[row[4]])

#fitting the decision tree to the data using entropy (ID3)
clf = tree.DecisionTreeClassifier(criterion='entropy')
clf = clf.fit(X, Y)

#plotting the decision tree
tree.plot_tree(
    clf,
    feature_names=['Age', 'Spectacle', 'Astigmatism', 'Tear'],
    class_names=['Yes', 'No'],  # order matches our class_map: 0='Yes', 1='No'
    filled=True,
    rounded=True
)
plt.show()
