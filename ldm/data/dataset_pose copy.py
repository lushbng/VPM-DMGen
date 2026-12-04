from torch.utils.data import Dataset
import albumentations as A
import os
import numpy as np
import json
import cv2
from PIL import Image
import seaborn as sns
import random

class PoseDataset(Dataset):
    def __init__(self,
                 map_file,
                 base_path,
                 image_size,
                 max_person_num,
                 keypoint_num,
                 keypoint_dim,
                 skeleton_width,
                 keypoint_thresh,
                 pose_skeleton,
                 phase,
                parse_file='None'  

                 ):
        assert phase in ['train', 'eval']
        self.phase = phase
        self.base_path = base_path
        with open(map_file, "r",encoding='utf-8') as f:
            self.map_json = json.load(f)
        self._length = len(self.map_json)
        
        data_list=list(self.map_json.keys())
        self.index_to_data = dict((k, data_list[k]) for k in range(self._length))

        self.image_size = image_size
        self.max_person_num=max_person_num
        self.keypoint_num=keypoint_num
        self.keypoint_dim=keypoint_dim
        
        keypoint_index=[ keypoint_i for keypoint_i in range(self.keypoint_num)]*self.max_person_num
        person_index=[ keypoint_i//self.keypoint_num for keypoint_i in range(self.keypoint_num*self.max_person_num)]
        self.person_keypoint_index=[[person_index[ii],keypoint_index[ii]] for ii in range(self.keypoint_num*self.max_person_num)]
        
        self.skeleton_width=skeleton_width
        self.keypoint_thresh=keypoint_thresh
        self.pose_skeleton=pose_skeleton
        self.color=sns.color_palette("hls", len(self.pose_skeleton))
        
        self.train_transform = A.Compose([
                A.HorizontalFlip(p=0.2), 
                #A.VerticalFlip(p=0.1), # do we need this?
                A.Rotate(p=0.1),
                A.SmallestMaxSize(max_size=self.image_size, interpolation=cv2.INTER_AREA),
                A.RandomCrop(width=self.image_size, height=self.image_size),
                A.OneOf([
                    A.HueSaturationValue(p=0.5), 
                    A.RGBShift(p=0.5)
                ], p=0.4),  
                A.RandomBrightnessContrast(p=0.2),
            ], keypoint_params=A.KeypointParams(format='xy', 
                                                label_fields=["person_keypoint_index"], 
                                                remove_invisible=True))   
        self.eval_transform = A.Compose([
                A.SmallestMaxSize(max_size=self.image_size, interpolation=cv2.INTER_AREA),
                A.RandomCrop(width=self.image_size, height=self.image_size),
            ], keypoint_params=A.KeypointParams(format='xy', 
                                                label_fields=["person_keypoint_index"], 
                                                remove_invisible=True))   
        self.parse_file=parse_file
        if self.parse_file != 'None': # ✅ 加载解析后的语言 json 文件
            with open(parse_file, "r", encoding="utf-8") as f:
                parsed_data = json.load(f)
            self.prompt_to_parse = parsed_data
        t=1
    def __len__(self):
        return self._length

    def __getitem__(self, i):
        def plot_kpts(img_draw, kpts, color=self.color, edgs=self.pose_skeleton,width=self.skeleton_width):     
            for idx, kpta, kptb in edgs:
                if int(kpts[kpta,0])!=-1 and \
                    int(kpts[kpta,1])!=-1 and \
                    int(kpts[kptb,0])!=-1 and \
                    int(kpts[kptb,1])!=-1 and \
                    kpts[kpta,2]>self.keypoint_thresh and \
                    kpts[kptb,2]>self.keypoint_thresh :
                    line_color = tuple([int(255*color_i) for color_i in color[idx]])
                    
                    cv2.line(img_draw, (int(kpts[kpta,0]),int(kpts[kpta,1])), (int(kpts[kptb,0]),int(kpts[kptb,1])), line_color,width)
                    
                    cv2.circle(img_draw, (int(kpts[kpta,0]),int(kpts[kpta,1])), width//2, line_color, -1)
                    cv2.circle(img_draw, (int(kpts[kptb,0]),int(kpts[kptb,1])), width//2, line_color, -1)


        example = self.map_json[self.index_to_data[i]]
        image = Image.open(os.path.join(self.base_path,example["img_path"]))
        if not image.mode == "RGB":
            image = image.convert("RGB")
        
        # default to score-sde preprocessing
        image = np.array(image).astype(np.uint8)
        
        # pose
        detected_results = np.load(os.path.join(self.base_path,example["pose_path"]),allow_pickle=True)["arr_0"]
        
        pose_list=[[0,0]  for ii in range(self.max_person_num*self.keypoint_num)]
        
        for detected_pose_i in range(min(len(detected_results),self.max_person_num)):
            for keypoint_i in range(self.keypoint_num):
                keypoints=detected_results[detected_pose_i]["keypoints"]
                if keypoints[keypoint_i,1]<int(image.shape[0])\
                    and keypoints[keypoint_i,0]<int(image.shape[1])\
                    and keypoints[keypoint_i,1]>=0\
                    and keypoints[keypoint_i,0]>=0:
                    pose_list[detected_pose_i*self.keypoint_num+keypoint_i][0]=keypoints[keypoint_i,0]
                    pose_list[detected_pose_i*self.keypoint_num+keypoint_i][1]=keypoints[keypoint_i,1]
        
        
        # augmentation
        if self.phase == 'train':
            transformed = self.train_transform(image=image, keypoints=pose_list, person_keypoint_index=self.person_keypoint_index)
        else:
            transformed = self.eval_transform(image=image, keypoints=pose_list, person_keypoint_index=self.person_keypoint_index)
            
        transformed_person_keypoint_index = transformed['person_keypoint_index']
        transformed_keypoints = transformed['keypoints']
        transformed_image = transformed['image'] 
        
        scaled_pose=np.array([-1,-1,0])*np.ones((self.max_person_num,self.keypoint_num,self.keypoint_dim))

        for detected_pose_i in range(min(len(detected_results),self.max_person_num)):
            for keypoint_i in range(self.keypoint_num):
                if [detected_pose_i,keypoint_i] in transformed_person_keypoint_index:
                    pos=transformed_person_keypoint_index.index([detected_pose_i,keypoint_i])
                    if detected_results[detected_pose_i]["keypoints"][keypoint_i,2]>self.keypoint_thresh:
                        scaled_pose[detected_pose_i,keypoint_i,0]=transformed_keypoints[pos][0]
                        scaled_pose[detected_pose_i,keypoint_i,1]=transformed_keypoints[pos][1]
                        scaled_pose[detected_pose_i,keypoint_i,2]=detected_results[detected_pose_i]["keypoints"][keypoint_i,2]
        
        scaled_image=transformed_image

        # normalize to [-1,1]
        return_example={}
        return_example["img_path"] = example["img_path"]
        return_example["jpg"] = (scaled_image / 255 *2 - 1.0).astype(np.float32)
        
        return_example["pose"] = scaled_pose
        
        if self.phase == 'train':
             if random.random() >= 0.5:
                return_example["txt"] = example['prompt']
                if self.parse_file != 'None':
                    tt=example["img_path"]
                    key = os.path.splitext(os.path.basename(example["img_path"]))[0]
                    caption_info = self.prompt_to_parse.get(key, None)
                    if caption_info is None:
                        print("没有对应的解析标签",example["img_path"])
                    return_example["scene_type"] = caption_info.get("scene_type", "")
                    return_example["subject"] = caption_info.get("subject", "")
                    return_example["action"] = caption_info.get("action", "")
             else:
                return_example["txt"]=""
                if self.parse_file != 'None':
                    return_example["scene_type"] = ""
                    return_example["subject"] = ""
                    return_example["action"] = ""
        else:
            return_example["txt"] = example["prompt"]
            if self.parse_file != 'None':
                    tt=example["img_path"]
                    key = os.path.splitext(os.path.basename(example["img_path"]))[0]
                    caption_info = self.prompt_to_parse.get(key, None)
                    if caption_info is None:
                        print("没有对应的解析标签",example["img_path"])
                    return_example["scene_type"] = caption_info.get("scene_type", "")
                    return_example["subject"] = caption_info.get("subject", "")
                    return_example["action"] = caption_info.get("action", "")
        
        pose_img = np.zeros((self.image_size,self.image_size,3))
        for person_i in range(self.max_person_num):
            if np.sum(scaled_pose[person_i,:,:])>0:
                try:
                    plot_kpts(pose_img, scaled_pose[person_i,:,:],self.color,self.pose_skeleton,self.skeleton_width)
                except:
                    print("Can not draw poses ... Skipping.")
        
        return_example["hint"]= (pose_img / 255 *2 - 1.0).astype(np.float32)
        return_example["pose_path"] = example["pose_path"]
        
        return return_example