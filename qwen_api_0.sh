#!/bin/bash

for (( i = 0; i < 24; i++ )); do
    proxychains4 python qwen_api.py --split $i
done
