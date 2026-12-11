function raster_scatter_layer(x, y, x_lim, y_lim, varargin)
% RASTER_SCATTER_LAYER  Render dense scatter points as a high-DPI raster layer.
%   Keeps axes, gridlines, reference lines, labels, and legends as crisp vector graphics
%   when exported with exportgraphics(..., 'ContentType', 'vector'), avoiding multi-MB PDFs.

    p = inputParser;
    addParameter(p, 'Width', 2400);
    addParameter(p, 'Height', 1600);
    addParameter(p, 'RadiusPx', 2);
    parse(p, varargin{:});

    W = p.Results.Width;
    H = p.Results.Height;
    r = p.Results.RadiusPx;

    mask = false(H, W);
    px = round((x(:) - x_lim(1)) / (x_lim(2) - x_lim(1)) * (W - 1)) + 1;
    py = round((y_lim(2) - y(:)) / (y_lim(2) - y_lim(1)) * (H - 1)) + 1;
    in_bounds = px >= 1 & px <= W & py >= 1 & py <= H;
    px = px(in_bounds);
    py = py(in_bounds);

    for ox = -r:r
        for oy = -r:r
            if ox*ox + oy*oy <= r*r + 1
                qx = max(1, min(W, px + ox));
                qy = max(1, min(H, py + oy));
                mask(sub2ind([H, W], qy, qx)) = true;
            end
        end
    end

    img = 255 * ones(H, W, 3, 'uint8');
    for c = 1:3
        ch = img(:, :, c);
        ch(mask) = 0;
        img(:, :, c) = ch;
    end

    image('XData', x_lim, 'YData', [y_lim(2), y_lim(1)], ...
          'CData', img, 'HandleVisibility', 'off');
    set(gca, 'Layer', 'top');
end
