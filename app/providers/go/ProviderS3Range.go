package main

// Trusted additive helper for bounded generated fixture range reads only.
import (
    "context"
    "fmt"
    "io"

    "github.com/aws/aws-sdk-go-v2/aws"
    "github.com/aws/aws-sdk-go-v2/service/s3"
)

func providerS3GetRange(bucket, key string, start, end int64) ([]byte, error) {
    if start < 0 || end < start || end >= 8192 {
        return nil, fmt.Errorf("Provider S3: invalid bounded range")
    }
    client, err := providerS3Client()
    if err != nil {
        return nil, err
    }
    result, err := client.GetObject(context.Background(), &s3.GetObjectInput{
        Bucket: aws.String(bucket), Key: aws.String(key),
        Range: aws.String(fmt.Sprintf("bytes=%d-%d", start, end)),
    })
    if err != nil {
        return nil, err
    }
    defer result.Body.Close()
    data, err := io.ReadAll(io.LimitReader(result.Body, end-start+2))
    if err != nil {
        return nil, err
    }
    if len(data) == 0 || int64(len(data)) > end-start+1 || result.ContentRange == nil {
        return nil, fmt.Errorf("Provider S3: invalid partial response")
    }
    return data, nil
}
