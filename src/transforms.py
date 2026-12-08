from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_light_train_transform(image_size: int = 224) -> transforms.Compose:
    """Light augmentation: random horizontal flip and small random crop."""
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_strong_train_transform(image_size: int = 224) -> transforms.Compose:
    """Strong augmentation: brightness/contrast shifts, grayscale, mild rotation, blur, partial crops."""
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.60, 1.0), ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.2, hue=0.05),
        transforms.RandomGrayscale(p=0.25),
        transforms.RandomApply(
            [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))],
            p=0.30,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_eval_transform(image_size: int = 224) -> transforms.Compose:
    """Deterministic evaluation preprocessing."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
