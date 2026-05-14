import torch

from nano_cond_gan import ConditionalDiscriminator, ConditionalGenerator


def test_generator_outputs_mnist_image_shape_and_range():
    torch.manual_seed(0)
    generator = ConditionalGenerator(z_dim=32, num_classes=10, label_dim=8, base_channels=32)

    z = torch.randn(4, 32)
    labels = torch.tensor([0, 1, 2, 3])
    fake = generator(z, labels)

    assert fake.shape == (4, 1, 28, 28)
    assert fake.amin() >= -1.0
    assert fake.amax() <= 1.0


def test_discriminator_outputs_one_logit_per_image():
    torch.manual_seed(1)
    discriminator = ConditionalDiscriminator(num_classes=10, label_dim=8, base_channels=32)

    images = torch.randn(4, 1, 28, 28)
    labels = torch.tensor([4, 5, 6, 7])
    logits = discriminator(images, labels)

    assert logits.shape == (4,)


def test_condition_label_changes_generator_output_for_same_noise():
    torch.manual_seed(2)
    generator = ConditionalGenerator(z_dim=32, num_classes=10, label_dim=8, base_channels=32)

    z = torch.randn(1, 32).repeat(2, 1)
    labels = torch.tensor([1, 8])
    fake = generator(z, labels)

    diff = (fake[0] - fake[1]).abs().mean()
    assert diff > 1e-5


def test_parameter_names_make_conditioning_visible():
    generator = ConditionalGenerator(z_dim=32, num_classes=10, label_dim=8, base_channels=32)
    discriminator = ConditionalDiscriminator(num_classes=10, label_dim=8, base_channels=32)

    generator_params = {name for name, _ in generator.named_parameters()}
    discriminator_params = {name for name, _ in discriminator.named_parameters()}

    assert any(name.startswith("label_embedding.") for name in generator_params)
    assert any(name.startswith("label_embedding.") for name in discriminator_params)
