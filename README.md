## "  Recipe Recommendation System (ALS)"


  ## Project Overview
  A scalable recipe recommendation system using the ALS collaborative filtering algorithm.
  Trained on the Food.com dataset using Apache Spark and MongoDB.
  Generates personalized Top-10 recipe recommendations for every user.


  ### Technologies Used
  - Apache Spark 3.1.2
  - MongoDB
  - Java 1.8 (Maven)
  - Python (Google Colab for cleaning)
  - Python (PyCharm for visualization)


  ### Dataset
  **Source:** Kaggle  
  [Food.com Recipes and Interactions](https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions)  
  **Files:**
  - RAW_recipes.csv
  - RAW_interactions.csv


  ### Data Cleaning
  Steps performed:
  - Removed missing values
  - Kept essential columns:
      - recipes: [id, name, ingredients, tags]
      - interactions: [user_id, recipe_id, rating]
  - Cleaned ingredients (list → lowercase)
  - Saved as:
      - cleaned_recipes.csv
      - cleaned_interactions.csv


  ### ALS Model
  Algorithm: ALS (Alternating Least Squares)  
  Hyperparameters tested:
  - maxIter: [5, 10, 15]
  - regParam: [0.01, 0.1, 1.0]  
  **Best Model:**
  - maxIter: 15
  - regParam: 0.1
  - RMSE: 0.653096


  ### Output
  - RMSE results: results/rmse_results.csv
  - Recommendations saved in MongoDB


  ### Visualizations
  - Heatmap (RMSE)
  - 3D Scatter Plot
  - Boxplot



autho: Boutiche Nada Ikram"
