import copy
import glob
import os
import random
from typing import Any, Dict, List, Optional

from llava.constants import DEFAULT_IMAGE_TOKEN
from llava.data.base import BaseDataset
from llava.media import Image, Video
from llava.utils import io, make_list


__all__ = ["AnimallamaClassificationDataset"]

def _remove_media_tokens(text: str) -> str:
    for token in ["<image>", "<video>"]:
        text = text.replace(token + "\n", "").replace("\n" + token, "").replace(token, "")
    return text.strip()

"""
data_path: json file path
media_dir: 图像所在文件夹
"""
class AnimallamaClassificationDataset(BaseDataset):
    def __init__(self, data_path: str, media_dir: Optional[str] = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.data_path = data_path
        self.media_dir = media_dir
        self.instances = io.load(self.data_path)
        global_batch_size = kwargs["global_batch_size"]
        self.enable_dynamic_res = self.data_args.image_aspect_ratio == "dynamic"
        self.enable_dynamic_res_s2 = self.data_args.image_aspect_ratio == "dynamic_s2"

        residual = global_batch_size - len(self.instances) % global_batch_size
        if residual != global_batch_size:
            if global_batch_size // len(self.instances) >= 2:
                self.instances = self.instances * (global_batch_size // len(self.instances))
                residual = global_batch_size - len(self.instances) % global_batch_size
            selected_elements = random.sample(range(len(self.instances)), residual)
            additional_instance = [self.instances[i] for i in selected_elements]
            self.instances.extend(additional_instance)

    def process(self, instance: Dict[str, Any]) -> List[Dict[str, Any]]:
        messages = copy.deepcopy(instance["conversations"])

        # Extract media from the instance
        medias = []
        if "image" in instance:
            for image_path in make_list(instance["image"]):
                image_path = image_path.replace("data1", "data2")
                medias.append(Image(image_path))
                # medias.append(Image(os.path.join(self.media_dir, image_path)))

        # NOTE(ligeng): quick workaround for idefics2_sft
        if "images" in instance:
            for image_path in make_list(instance["images"]):
                image_path = image_path.replace("data1", "data2")
                medias.append(Image(image_path))
                break
                # medias.append(Image(os.path.join(self.media_dir, image_path)))

        # Remove media tokens from messages
        for message in messages:
            message["value"] = _remove_media_tokens(message["value"])

        # Add media to the beginning of the first message
        messages[0]["value"] = medias + [messages[0]["value"]]
        return messages

