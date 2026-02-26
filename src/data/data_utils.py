import random
from dataclasses import dataclass

import torch

color_tokens = [
    '#000000', '#FFFFFF', '#FF0000', '#00FF00', '#0000FF', '#FFFF00', '#FF00FF', '#00FFFF',
    '#800000', '#008000', '#000080', '#808000', '#800080', '#008080', '#808080', '#C0C0C0',
    '#FFA500', '#FF1493', '#8A2BE2', '#20B2AA', '#32CD32', '#FFD700', '#DC143C', '#4B0082',
    '#7FFF00', '#D2691E', '#FF69B4', '#1E90FF', '#9932CC', '#00CED1', '#FF4500', '#2E8B57',
    '#8B0000', '#483D8B', '#2F4F4F', '#8B4513', '#556B2F', '#006400', '#800080', '#4682B4',
    '#A0522D', '#B8860B', '#6A5ACD', '#5F9EA0', '#CD5C5C', '#708090', '#FFB6C1', '#E6E6FA'
]


@dataclass
class Brushstroke:
    h_coord: int  # Starting row (height coordinate, 0 to N-1)
    w_coord: int  # Starting column (width coordinate, 0 to N-1)
    size: int  # Brush thickness in pixels (e.g., size=1 for thin stroke)
    direction: int  # Direction in degrees (0 to 180)
    length: int  # Length of the stroke in pixels (does not exceed N)
    color: int


class BrushstrokeTokenizer:
    """
    class that contains canvas settings that define mapping for a brushstroke to tokens
    """

    def __init__(self, canvas_size: int, max_brush_width: int, max_brush_length: int = 20, num_brush_angles: int = 360):
        super().__init__()
        self.canvas_size = canvas_size
        self.max_brush_width = max_brush_width
        self.num_brush_angles = num_brush_angles
        self.max_brush_length = max_brush_length

    def to_tokens(self, brushstroke: Brushstroke) -> list[int]:
        if brushstroke.h_coord >= self.canvas_size:
            raise ValueError(f"Incorrect y position. Should be within range [0, {self.canvas_size - 1}]")
        if brushstroke.w_coord >= self.canvas_size:
            raise ValueError(f"Incorrect x position. Should be within range [0, {self.canvas_size - 1}]")
        if brushstroke.size < 1:
            raise ValueError(f"Brushstroke size must be greater than 0")
        if brushstroke.size > self.max_brush_width:
            raise ValueError(f"Brushstroke size must not exceed {self.max_brush_width}")
        if brushstroke.length < 1:
            raise ValueError(f"Brushstroke length must be greater than 0")
        if brushstroke.length > self.max_brush_length:
            raise ValueError(f"Brushstroke length must not exceed {self.max_brush_length}")
        if not 0 <= brushstroke.color < len(color_tokens):
            raise ValueError(f"Incorrect color. Should be within range [0, {len(color_tokens) - 1}]")

        return [
            brushstroke.h_coord,
            brushstroke.w_coord + self.canvas_size,
            brushstroke.size - 1 + self.canvas_size * 2,
            brushstroke.direction + self.canvas_size * 2 + self.max_brush_width,
            brushstroke.length - 1 + self.canvas_size * 2 + self.max_brush_width + self.num_brush_angles,
            brushstroke.color + self.canvas_size * 2 + self.max_brush_width + self.num_brush_angles + self.max_brush_length,
        ]

    def get_separator_token(self) -> int:
        """
        Returns separator tokens id. It equals number of all brushstroke tokens
        :return: separator tokens id
        """
        number = self.canvas_size * 2 + self.max_brush_width + self.num_brush_angles + self.max_brush_length + len(
            color_tokens)

        return number


    def get_total_number_of_brush_tokens(self) -> int:
        return self.get_separator_token() + 1


    def get_random_brushstroke(self) -> Brushstroke:
        min_coord, max_coord = 0, self.canvas_size
        min_brush_width, max_brush_width = 1, self.max_brush_width
        min_angle, max_angle = 0, self.num_brush_angles
        min_length, max_length = 1, self.max_brush_length
        min_color, max_color = 0, len(color_tokens) - 1

        return Brushstroke(
            h_coord=random.randint(min_coord, max_coord - 1),
            w_coord=random.randint(min_coord, max_coord - 1),
            size=random.randint(min_brush_width, max_brush_width - 1),
            direction=random.randint(min_angle, max_angle - 1),
            length=random.randint(min_length, max_length),
            color=random.randint(min_color, max_color),
        )

    def _get_token_start_indices(self) -> tuple[int, int, int, int, int]:
        return (
            self.canvas_size,
            self.canvas_size * 2,
            self.canvas_size * 2 + self.max_brush_width,
            self.canvas_size * 2 + self.max_brush_width + self.num_brush_angles,
            self.canvas_size * 2 + self.max_brush_width + self.num_brush_angles + self.max_brush_length,
        )

    def tokens_to_brushstrokes(self, tokens: torch.Tensor) -> list[Brushstroke]:
        """
        Converts list of tokens into list of brushstrokes. Can produce incorrect brushstrokes.
        :param tokens: tensor of int in shape [N] where N - is the number of tokens
        :return:
        """
        chunks = []
        current_chunk = []

        for token in tokens:
            if token == self.get_separator_token():
                if current_chunk:
                    chunks.append(current_chunk)
                    current_chunk = []
            else:
                current_chunk.append(token)

        if current_chunk:
            chunks.append(current_chunk)

        # Token ranges
        w_start, s_start, d_start, l_start, color_start = self._get_token_start_indices()

        # Convert each chunk to a Brushstroke
        brushstrokes = []
        for chunk in chunks:
            if len(chunk) == 6:
                h_coord, w_token, s_token, d_token, l_token, color_token = chunk
                brushstrokes.append(Brushstroke(
                    h_coord=h_coord,
                    w_coord=w_token - w_start,
                    size=(s_token - s_start) + 1,
                    direction=d_token - d_start,
                    length=(l_token - l_start) + 1,
                    color=(color_token - color_start),
                ))

        return brushstrokes


def hex_to_rgb(hex_str: str) -> tuple[int, int, int]:
    """
    Convert a hex color string to an RGB tuple.

    Args:
        hex_str: Hex color string (e.g., "1E90FF", "#1E90FF", "ff00ff")

    Returns:
        Tuple of three integers (r, g, b) in range 0-255

    Examples:
        >>> hex_to_rgb("1E90FF")
        (30, 144, 255)
        >>> hex_to_rgb("#FF0000")
        (255, 0, 0)
        >>> hex_to_rgb("00ff00")
        (0, 255, 0)
    """
    # Remove leading '#' if present
    hex_str = hex_str.lstrip('#')

    # Handle shorthand notation (e.g., "FFF" -> "FFFFFF")
    if len(hex_str) == 3:
        hex_str = ''.join([c * 2 for c in hex_str])

    # Convert hex to integer and extract RGB components
    hex_int = int(hex_str, 16)

    # Using bit shifting
    r = (hex_int >> 16) & 0xFF
    g = (hex_int >> 8) & 0xFF
    b = hex_int & 0xFF

    return (r, g, b)


def render_brushstrokes_on_canvas(brushstrokes: list[Brushstroke], brushstroke_tokenizer: BrushstrokeTokenizer) -> torch.Tensor:
    """
    Renders a list of brushstrokes onto a square canvas (N x N tensor).
    The input canvas is assumed to be filled with zeros.
    Each brushstroke is rendered as a capsule-shaped stroke (straight line segment
    with rounded ends) by setting covered pixels to 1 (no antialiasing, hard edges).
    Strokes are rendered in the order provided (though for binary 0/1 painting,
    order only matters if you later extend to multi-value or alpha).

    Returns the painted canvas (new tensor, input canvas is not modified).
    """

    canvas = torch.zeros(brushstroke_tokenizer.canvas_size, brushstroke_tokenizer.canvas_size)

    if canvas.ndim != 2 or canvas.shape[0] != canvas.shape[1]:
        raise ValueError("Canvas must be a square 2D tensor (N, N)")

    N = canvas.shape[0]
    device = canvas.device
    dtype = canvas.dtype

    # Clone to avoid modifying the input
    painted = canvas.clone().unsqueeze(0).repeat(3, 1, 1)

    # Pre-compute coordinate grids once (rows = y, columns = x)
    rows = torch.arange(N, device=device, dtype=dtype)
    cols = torch.arange(N, device=device, dtype=dtype)
    y_grid, x_grid = torch.meshgrid(rows, cols, indexing="ij")  # y_grid[i,j] = i, x_grid[i,j] = j

    for stroke in brushstrokes:
        # Starting point (center of the stroke start)
        y0 = torch.as_tensor(stroke.h_coord, device=device, dtype=dtype)
        x0 = torch.as_tensor(stroke.w_coord, device=device, dtype=dtype)

        # Stroke parameters
        dir_deg = torch.as_tensor(stroke.direction, device=device, dtype=dtype)
        length = torch.as_tensor(stroke.length, device=device, dtype=dtype)
        radius = torch.as_tensor(stroke.size, device=device, dtype=dtype) / 2.0

        # Direction vector
        theta = dir_deg * (torch.pi / 180.0)
        vx = length * torch.cos(theta)
        vy = length * torch.sin(theta)

        # Avoid division by zero (handles length ≈ 0 gracefully → becomes a disk)
        len_sq = vx ** 2 + vy ** 2 + 1e-8

        # Projection parameter t along the segment [0, 1]
        t = ((x_grid - x0) * vx + (y_grid - y0) * vy) / len_sq
        t = torch.clamp(t, 0.0, 1.0)

        # Closest point on the segment
        proj_x = x0 + t * vx
        proj_y = y0 + t * vy

        # Squared distance from pixel center to the closest point
        dist_sq = (x_grid - proj_x) ** 2 + (y_grid - proj_y) ** 2

        # Mask of pixels covered by this stroke (capsule shape)
        mask = dist_sq <= radius ** 2

        try:
            color = hex_to_rgb(color_tokens[stroke.color])
        except IndexError:  # skip stroke if incorrect color token
            continue

        red_mask = mask.float() * (color[0] / 256.0)
        green_mask = mask.float() * (color[1] / 256.0)
        blue_mask = mask.float() * (color[2] / 256.0)

        # Set covered pixels to 1 (union over all strokes)
        painted[0] = torch.maximum(painted[0], red_mask.to(dtype))
        painted[1] = torch.maximum(painted[1], green_mask.to(dtype))
        painted[2] = torch.maximum(painted[2], blue_mask.to(dtype))

    return painted


def render_brushstroke_tokens(batch_of_tokens: torch.Tensor, brushstroke_tokenizer: BrushstrokeTokenizer) -> torch.Tensor:
    canvas_list = [
        render_brushstrokes_on_canvas(
            brushstroke_tokenizer.tokens_to_brushstrokes(token_seq),
            brushstroke_tokenizer
        )
        for token_seq in batch_of_tokens
    ]
    return torch.stack(canvas_list)


def generate_canvas_batch(batch_size: int, num_brushstrokes: int, brushstroke_tokenizer: BrushstrokeTokenizer) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generates random brushstrokes and then returns canvas with brushstrokes rendered on it and returns brushstroke sequence
    turned into token sequence.

    :param batch_size:
    :param num_brushstrokes: Number of brushstrokes on one canvas
    :param brushstroke_tokenizer: BrushstrokeTokenizer object
    :return: tuple of canvas batch (B, 3, H, W) and corresponding token batch (B, num_tokens)
    """

    brushstrokes_batch = [
        [
            brushstroke_tokenizer.get_random_brushstroke()
            for _ in range(num_brushstrokes)
        ]
        for _ in range(batch_size)
    ]
    canvas_batch = torch.stack([
        render_brushstrokes_on_canvas(brushstrokes_per_canvas, brushstroke_tokenizer)
        for brushstrokes_per_canvas in brushstrokes_batch
    ])
    tokens_batch = torch.stack([
        torch.as_tensor(brushstroke_seq_to_token_seq(brushstroke_tokenizer, brushstrokes_per_canvas), dtype=torch.long)
        for brushstrokes_per_canvas in brushstrokes_batch
    ])

    return canvas_batch, tokens_batch


def flatten(nested_list: list[list[int]]) -> list[int]:
    return [item for sublist in nested_list for item in sublist]


def brushstroke_seq_to_token_seq(brushstroke_tokenizer: BrushstrokeTokenizer,
                                 brushstrokes_per_canvas: list[Brushstroke]) -> list[int]:
    separator_token = brushstroke_tokenizer.get_separator_token()
    tokens_list = [brushstroke_tokenizer.to_tokens(b) for b in brushstrokes_per_canvas]
    out_list = [tokens + [separator_token] for tokens in tokens_list]

    return flatten(out_list)[:-1]


