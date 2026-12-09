#under R 4.4.2
library(readxl)

NYC_BNB <- read_excel("C://Users/jiayu/Downloads/AB_NYC_2019.xlsx")

summary(NYC_BNB)
str(NYC_BNB)

cor_matrix <- cor(
cor(NYC_BNB[, c("latitude","longitude","price", "minimum_nights","number_of_reviews","last_review","reviews_per_month",
"calculated_host_listings_count", "availability_365")], use = "complete.obs"))
cor_matrix

