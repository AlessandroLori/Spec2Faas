package main

// Deployment-only transport. Validation and profiling keep the original
// provider helper and its original build image, unchanged.
import (
	"context"
	"fmt"
	"net"
	"net/http"
	"net/netip"
	"os"
	"time"
)

func reliqDeploymentAddress(endpoint string) (string, error) {
	// Both variables are supplied by the deployment infrastructure, never by
	// the event. Only a canonical RFC1918 IPv4:4566 endpoint is accepted.
	const prefix = "http://"
	if endpoint != os.Getenv("RELIQ_PROVIDER_DEPLOYMENT_ENDPOINT") || len(endpoint) <= len(prefix) || endpoint[:len(prefix)] != prefix {
		return "", fmt.Errorf("provider deployment: missing or mismatched endpoint")
	}
	addr, err := netip.ParseAddrPort(endpoint[len(prefix):])
	if err != nil || !addr.Addr().Is4() || !addr.Addr().IsPrivate() || addr.Port() != 4566 || endpoint != prefix+addr.String() {
		return "", fmt.Errorf("provider deployment: unexpected endpoint")
	}
	return addr.String(), nil
}

type reliqDeploymentTransport struct {
	address string
	next    http.RoundTripper
}

func (t reliqDeploymentTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.URL == nil || req.URL.Scheme != "http" || req.URL.Host != t.address || req.URL.User != nil || req.URL.Opaque != "" || (req.Host != "" && req.Host != t.address) {
		return nil, fmt.Errorf("provider deployment: unexpected request destination")
	}
	return t.next.RoundTrip(req)
}

func reliqDeploymentHTTPClient(endpoint string) (*http.Client, error) {
	address, err := reliqDeploymentAddress(endpoint)
	if err != nil {
		return nil, err
	}
	transport := &http.Transport{
		Proxy: nil,
		// These helpers create a client per operation. Avoid idle connections
		// surviving that operation in the temporary deployment.
		DisableKeepAlives: true,
		DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
			if addr != address {
				return nil, fmt.Errorf("provider deployment: unexpected dial destination")
			}
			return (&net.Dialer{Timeout: 10 * time.Second}).DialContext(ctx, network, addr)
		},
	}
	return &http.Client{
		Transport: reliqDeploymentTransport{address: address, next: transport},
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return fmt.Errorf("provider deployment: redirects disabled")
		},
	}, nil
}
