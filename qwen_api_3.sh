#!/bin/bash
for (( i = 75; i < 99; i++ )); do
    proxychains4 python qwen_api.py --split $i
done
