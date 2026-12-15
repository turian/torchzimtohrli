// Command project exposes the GitHub-hosted development checks.
package main

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
)

func main() {
	if len(os.Args) != 2 {
		fmt.Fprintln(os.Stderr, "usage: project help|test|verify|deploy")
		os.Exit(2)
	}
	switch os.Args[1] {
	case "help":
		fmt.Println(`make test     Wait for CPU and distribution checks at HEAD on GitHub Actions.
make verify   Wait for the same checks. "make check" is an alias.
              Requires bakery ci-wait, GitHub read access and a pushed commit.
              See docs/packaging.md for scope. These checks do not qualify a release.
make deploy   Unavailable. Publication requires separate approval.`)
	case "test", "verify":
		cmd := exec.Command("bakery", "ci-wait", "-workflow", "ci")
		cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
		if err := cmd.Run(); err != nil {
			var status *exec.ExitError
			if errors.As(err, &status) {
				os.Exit(status.ExitCode())
			}
			fmt.Fprintln(os.Stderr, "BLOCKED: cannot run bakery ci-wait:", err)
			os.Exit(2)
		}
	case "deploy":
		fmt.Fprintln(os.Stderr, "BLOCKED: publication is disabled pending independent qualification and approval")
		os.Exit(2)
	default:
		fmt.Fprintln(os.Stderr, "unsupported target:", os.Args[1])
		os.Exit(2)
	}
}
