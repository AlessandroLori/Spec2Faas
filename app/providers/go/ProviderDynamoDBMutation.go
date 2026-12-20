package main

// Additional official SDK operations for generated deterministic CRUD fixtures.
// The original deployed helper remains byte-identical.
import (
    "context"
    "fmt"
    "sort"
    "strings"

    "github.com/aws/aws-sdk-go-v2/aws"
    "github.com/aws/aws-sdk-go-v2/feature/dynamodb/attributevalue"
    "github.com/aws/aws-sdk-go-v2/service/dynamodb"
    "github.com/aws/aws-sdk-go-v2/service/dynamodb/types"
)

func providerDynamoUpdate(table, pkName, pkValue, skName, skValue string, data map[string]interface{}) error {
    client, name, err := providerDynamoClient(table)
    if err != nil { return err }
    if len(data) == 0 { return fmt.Errorf("DynamoDB: empty update") }
    keys := make([]string, 0, len(data))
    for k := range data { if k == pkName || k == skName { return fmt.Errorf("DynamoDB: update key") }; keys = append(keys, k) }
    sort.Strings(keys)
    names := map[string]string{}
    values := map[string]types.AttributeValue{}
    parts := make([]string, 0, len(keys))
    for i, k := range keys {
        attr := fmt.Sprintf("#a%d", i)
        val := fmt.Sprintf(":v%d", i)
        value, err := attributevalue.Marshal(data[k])
        if err != nil { return err }
        names[attr] = k
        values[val] = value
        parts = append(parts, attr+" = "+val)
    }
    _, err = client.UpdateItem(context.Background(), &dynamodb.UpdateItemInput{
        TableName: aws.String(name),
        Key: map[string]types.AttributeValue{pkName: &types.AttributeValueMemberS{Value: pkValue}, skName: &types.AttributeValueMemberS{Value: skValue}},
        UpdateExpression: aws.String("SET "+strings.Join(parts,", ")),
        ExpressionAttributeNames: names, ExpressionAttributeValues: values,
    })
    return err
}

func providerDynamoDelete(table, pkName, pkValue, skName, skValue string) error {
    client, name, err := providerDynamoClient(table)
    if err != nil { return err }
    _, err = client.DeleteItem(context.Background(), &dynamodb.DeleteItemInput{
        TableName: aws.String(name),
        Key: map[string]types.AttributeValue{pkName: &types.AttributeValueMemberS{Value: pkValue}, skName: &types.AttributeValueMemberS{Value: skValue}},
    })
    return err
}
