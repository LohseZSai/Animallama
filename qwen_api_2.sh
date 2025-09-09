#!/bin/bash
for (( i = 49; i < 75; i++ )); do
    proxychains4 python qwen_api.py --split $i
done
