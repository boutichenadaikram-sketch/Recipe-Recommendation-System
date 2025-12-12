//Connect to MongoDB
//Preprocess data
//Trains ALS models
//Evaluate (use rmse to pick the best modal )
//save results (csv file + recommendation in mongo Db )

package com.Nada.individualproject;

import org.apache.spark.SparkConf;
import org.apache.spark.api.java.JavaSparkContext;
import org.apache.spark.ml.evaluation.RegressionEvaluator;
import org.apache.spark.ml.recommendation.ALS;
import org.apache.spark.ml.recommendation.ALSModel;
import org.apache.spark.sql.*;
import com.mongodb.spark.MongoSpark;
import com.mongodb.spark.config.ReadConfig;

import java.io.PrintWriter;
import java.util.HashMap;
import java.util.Map;

public class Main {
    public static void main(String[] args) throws Exception {
        // Spark configuration
        SparkConf conf = new SparkConf()
                .setAppName("RecipeRecommenderSystem")
                .setMaster("local")
                .set("spark.mongodb.input.uri", "mongodb://127.0.0.1/recipesDB.interactions")
                .set("spark.mongodb.output.uri", "mongodb://127.0.0.1/recipesDB.recommendations");

        JavaSparkContext jsc = new JavaSparkContext(conf);
        SparkSession spark = SparkSession.builder().config(conf).getOrCreate();

        // Load interactions collection from MongoDB
        Map<String, String> readOverrides = new HashMap<>();
        readOverrides.put("uri", "mongodb://127.0.0.1/recipesDB.interactions");
        ReadConfig readConfig = ReadConfig.create(jsc).withOptions(readOverrides);
        Dataset<Row> interactions = MongoSpark.load(jsc, readConfig).toDF();

        // Prepare ratings dataset
        Dataset<Row> ratings = interactions
                .withColumn("user", interactions.col("user_id").cast("int"))
                .withColumn("item", interactions.col("recipe_id").cast("int"))
                .withColumn("rating", interactions.col("rating").cast("float"))
                .drop("user_id")
                .drop("recipe_id");

        // Split into training and test sets
        Dataset<Row>[] splits = ratings.randomSplit(new double[]{0.8, 0.2}, 1234L);
        Dataset<Row> training = splits[0];
        Dataset<Row> test = splits[1];

        // Hyperparameters to tune
        int[] maxIters = {5, 10, 15};
        double[] regParams = {0.01, 0.1, 1.0};

        double bestRmse = Double.MAX_VALUE;
        int bestMaxIter = 0;
        double bestRegParam = 0.0;
        ALSModel bestModel = null;

        RegressionEvaluator evaluator = new RegressionEvaluator()
                .setMetricName("rmse")
                .setLabelCol("rating")
                .setPredictionCol("prediction");

        // Prepare CSV writer for RMSE results
        PrintWriter writer = new PrintWriter("rmse_results.csv");
        writer.println("maxIter,regParam,rmse");

        // Grid search tuning
        for (int maxIter : maxIters) {
            for (double regParam : regParams) {
                ALS als = new ALS()
                        .setMaxIter(maxIter)
                        .setRegParam(regParam)
                        .setUserCol("user")
                        .setItemCol("item")
                        .setRatingCol("rating")
                        .setColdStartStrategy("drop");

                ALSModel model = als.fit(training);

                Dataset<Row> predictions = model.transform(test);
                double rmse = evaluator.evaluate(predictions);

                System.out.println(String.format("MaxIter: %d, RegParam: %.2f => RMSE: %.4f", maxIter, regParam, rmse));
                writer.println(maxIter + "," + regParam + "," + rmse);

                if (rmse < bestRmse) {
                    bestRmse = rmse;
                    bestMaxIter = maxIter;
                    bestRegParam = regParam;
                    bestModel = model;
                }
            }
        }
        writer.close();

        System.out.println("\n✅ Best RMSE = " + bestRmse);
        System.out.println("With MaxIter = " + bestMaxIter + " and RegParam = " + bestRegParam);

        // Save best recommendations to MongoDB
        Dataset<Row> userRecs = bestModel.recommendForAllUsers(10);
        userRecs.write()
                .format("mongo")
                .mode("overwrite")
                .option("collection", "recommendations")
                .save();

        System.out.println("✅ ALS recommendations saved to MongoDB.");

        // Stop Spark
        spark.stop();
        jsc.close();
    }
}




