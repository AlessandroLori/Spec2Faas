package main

// Generic NoSQL operations on the isolated DynamoDB emulator, not benchmark logic.
import (
	"context"
	"fmt"
	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/feature/dynamodb/attributevalue"
	"github.com/aws/aws-sdk-go-v2/service/dynamodb"
	"github.com/aws/aws-sdk-go-v2/service/dynamodb/types"
	"os"
	"strings"
)

func providerDynamoClient(table string) (*dynamodb.Client, string, error) {
	endpoint := os.Getenv("AWS_ENDPOINT_URL_DYNAMODB")
	name := os.Getenv("NOSQL_STORAGE_TABLE_" + table)
	if endpoint != "http://floci-aws:4566" || os.Getenv("AWS_ACCESS_KEY_ID") != "test" || os.Getenv("AWS_SECRET_ACCESS_KEY") != "test" || !strings.HasPrefix(name, "spec2faas-provider-") {
		return nil, "", fmt.Errorf("DynamoDB: missing isolated endpoint, credentials or table mapping")
	}
	cfg := aws.Config{Region: "us-east-1", Credentials: aws.CredentialsProviderFunc(func(context.Context) (aws.Credentials, error) {
		return aws.Credentials{AccessKeyID: "test", SecretAccessKey: "test", Source: "floci-dynamodb"}, nil
	})}
	return dynamodb.NewFromConfig(cfg, func(o *dynamodb.Options) { o.BaseEndpoint = aws.String(endpoint) }), name, nil
}

func providerDynamoInsert(table, pkName, pkValue, skName, skValue string, data map[string]interface{}) error {
	client, name, err := providerDynamoClient(table)
	if err != nil {
		return err
	}
	item, err := attributevalue.MarshalMap(data)
	if err != nil {
		return err
	}
	if item == nil {
		item = map[string]types.AttributeValue{}
	}
	item[pkName] = &types.AttributeValueMemberS{Value: pkValue}
	item[skName] = &types.AttributeValueMemberS{Value: skValue}
	_, err = client.PutItem(context.Background(), &dynamodb.PutItemInput{TableName: aws.String(name), Item: item})
	return err
}

func providerDynamoGet(table, pkName, pkValue, skName, skValue string) (map[string]interface{}, error) {
	client, name, err := providerDynamoClient(table)
	if err != nil {
		return nil, err
	}
	response, err := client.GetItem(context.Background(), &dynamodb.GetItemInput{TableName: aws.String(name), Key: map[string]types.AttributeValue{pkName: &types.AttributeValueMemberS{Value: pkValue}, skName: &types.AttributeValueMemberS{Value: skValue}}})
	if err != nil {
		return nil, err
	}
	if len(response.Item) == 0 {
		return nil, fmt.Errorf("DynamoDB: item not found")
	}
	var result map[string]interface{}
	err = attributevalue.UnmarshalMap(response.Item, &result)
	return result, err
}

func providerDynamoQuery(table, pkName, pkValue string) ([]map[string]interface{}, error) {
	client, name, err := providerDynamoClient(table)
	if err != nil {
		return nil, err
	}
	// The original SeBS AWS wrapper issues a single Query request, not a paginator.
	response, err := client.Query(context.Background(), &dynamodb.QueryInput{TableName: aws.String(name), KeyConditionExpression: aws.String("#pk = :keyvalue"), ExpressionAttributeNames: map[string]string{"#pk": pkName}, ExpressionAttributeValues: map[string]types.AttributeValue{":keyvalue": &types.AttributeValueMemberS{Value: pkValue}}})
	if err != nil {
		return nil, err
	}
	result := make([]map[string]interface{}, 0, len(response.Items))
	err = attributevalue.UnmarshalListOfMaps(response.Items, &result)
	return result, err
}
