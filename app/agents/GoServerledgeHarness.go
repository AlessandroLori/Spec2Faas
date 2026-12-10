package main

// Adattatore generico per il base Executor di ServerlEdge.
// Il sorgente Go validato e' compilato senza modifiche accanto a questo file.
// Il target e' sostituito con l'entry point verificato dall'orchestratore.

import (
    "encoding/json"
    "errors"
    "fmt"
    "os"
    "reflect"
)

var functionTarget = reflect.ValueOf(__REDATASET_ENTRY_POINT__)

func runServerledgeFunction() error {
    paramsFile := os.Getenv("PARAMS_FILE")
    resultFile := os.Getenv("RESULT_FILE")
    if paramsFile == "" || resultFile == "" {
        return errors.New("PARAMS_FILE o RESULT_FILE mancante")
    }
    contents, err := os.ReadFile(paramsFile)
    if err != nil {
        return fmt.Errorf("lettura PARAMS_FILE: %w", err)
    }
    var params map[string]json.RawMessage
    if err := json.Unmarshal(contents, &params); err != nil {
        return fmt.Errorf("parametri non JSON: %w", err)
    }
    rawArgs, ok := params["args"]
    if !ok {
        return errors.New("chiave args mancante")
    }
    var argsJSON []json.RawMessage
    if err := json.Unmarshal(rawArgs, &argsJSON); err != nil {
        return fmt.Errorf("args non e' un array JSON: %w", err)
    }
    signature := functionTarget.Type()
    if signature.IsVariadic() || signature.NumIn() != len(argsJSON) || signature.NumOut() == 0 {
        return errors.New("firma Go non compatibile con la chiamata posizionale")
    }
    // Keep the result contract identical to GoHarness.go (validation/profiling).
    outputCount := signature.NumOut()
    hasError := false
    if outputCount > 1 {
        errorType := reflect.TypeOf((*error)(nil)).Elem()
        for i := 0; i < outputCount; i++ {
            if signature.Out(i).Implements(errorType) {
                if i != outputCount-1 {
                    return errors.New("firma Go non supportata: error deve essere l'ultimo output")
                }
                hasError = true
            }
        }
    }
    args := make([]reflect.Value, len(argsJSON))
    for i, raw := range argsJSON {
        holder := reflect.New(signature.In(i))
        if err := json.Unmarshal(raw, holder.Interface()); err != nil {
            return fmt.Errorf("argomento %d: %w", i, err)
        }
        args[i] = holder.Elem()
    }
    results := functionTarget.Call(args)
    if hasError {
        if failure := results[len(results)-1].Interface(); failure != nil {
            return fmt.Errorf("errore restituito dalla funzione Go: %v", failure)
        }
        results = results[:len(results)-1]
    }
    var result interface{}
    if len(results) == 1 {
        result = results[0].Interface()
    } else {
        values := make([]interface{}, len(results))
        for i, value := range results {
            values[i] = value.Interface()
        }
        result = values
    }
    encoded, err := json.Marshal(result)
    if err != nil {
        return fmt.Errorf("output non serializzabile: %w", err)
    }
    if err := os.WriteFile(resultFile, encoded, 0600); err != nil {
        return fmt.Errorf("scrittura RESULT_FILE: %w", err)
    }
    return nil
}

func main() {
    if err := runServerledgeFunction(); err != nil {
        fmt.Fprintln(os.Stderr, err)
        os.Exit(1)
    }
}
