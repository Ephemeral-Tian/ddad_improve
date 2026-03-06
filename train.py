import torch
import os
import torch.nn as nn
from dataset import *

from dataset import *
from loss import *


def trainer(model, category, config):
    '''
    Training the UNet model
    :param model: the UNet model
    :param category: the category of the dataset
    '''
    # optimizer = torch.optim.AdamW(
    #     model.parameters(), lr=config.model.learning_rate)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.model.learning_rate, weight_decay=config.model.weight_decay
    )
    train_dataset = Dataset_maker(
        root= config.data.data_dir,
        category=category,
        config = config,
        is_train=True,
    )
    trainloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config.data.batch_size,
        shuffle=True,
        num_workers=config.model.num_workers,
        drop_last=True,
    )
    if not os.path.exists('checkpoints'):
        os.mkdir('checkpoints')
    if not os.path.exists(config.model.checkpoint_dir):
        os.mkdir(config.model.checkpoint_dir)


    best_loss = float('inf')

    for epoch in range(config.model.epochs):
        epoch_loss = 0.0
        num_steps = 0
        for step, batch in enumerate(trainloader):
            optimizer.zero_grad()
            # loss = 0
            # for _ in range(2):
            t = torch.randint(0, config.model.trajectory_steps, (batch[0].shape[0],), device=config.model.device).long()
            loss = get_loss(model, batch[0], t, config) 
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            num_steps += 1

        avg_epoch_loss = epoch_loss / max(num_steps, 1)
        print(f"Epoch {epoch+1} | Loss: {avg_epoch_loss}")

        if config.model.save_model:
            if avg_epoch_loss < best_loss:
                # 更新最佳loss
                best_loss = avg_epoch_loss
                # 创建保存路径
                model_save_dir = os.path.join(os.getcwd(), config.model.checkpoint_dir, category)
                os.makedirs(model_save_dir, exist_ok=True)
                # 保存最佳模型（可以覆盖成同一个文件，也可以按epoch命名）
                torch.save(model.state_dict(), os.path.join(model_save_dir, "best_model"))
                # 如果你想保留历史最佳记录，用这个：
                # torch.save(model.state_dict(), os.path.join(model_save_dir, f"best_model_epoch_{epoch+1}"))
                print(f"✅ 最佳模型已保存！Epoch: {epoch + 1} | Best Loss: {best_loss}")
                
