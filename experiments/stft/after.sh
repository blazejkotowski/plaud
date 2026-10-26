#!/bin/zsh
# Run a queue after another one has scored:  after.sh LOG CMD...   (waits for ^scored in LOG, then runs CMD)
until grep -q "^scored" $1; do sleep 60; done
shift
"$@"
