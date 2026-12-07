function result = modern_inspect_patchcore(modelFile, imageFile)
% Inspect one image and render score, heatmap, binary mask, and exact contour.
arguments
    modelFile (1,1) string {mustBeFile}
    imageFile (1,1) string {mustBeFile}
end
loaded = load(modelFile, "model");
model = loaded.model;
I = imresize(im2uint8(imread(imageFile)), [256 256]);
if size(I,3) == 1, I = repmat(I,1,1,3); end

tic;
[isAnomaly, score, map] = classify(model.detector, I);
elapsedMs = 1000 * toc;
map = double(map);

mask = map >= model.mapMaskThreshold;
mask = imopen(mask, strel("disk", 2));
mask = imclose(mask, strel("disk", 3));
mask = bwareaopen(mask, 20);
boundary = bwperim(mask, 8);

overlay = im2double(I);
overlay(:,:,1) = max(overlay(:,:,1), double(boundary));
overlay(:,:,2) = overlay(:,:,2) .* ~boundary;
overlay(:,:,3) = overlay(:,:,3) .* ~boundary;

figure(Name="Project 15 | Native MATLAB PatchCore", Color="w", Position=[120 120 1250 520]);
tiledlayout(1,4, TileSpacing="compact", Padding="compact");
nexttile, imshow(I), title("Original image")
nexttile, imshow(anomalyMapOverlay(I,map,MapRange=[0 model.mapDisplayMax],Blend="equal")), title("Anomaly heatmap")
nexttile, imshow(mask), title("Binary mask")
nexttile, imshow(overlay), title("Localized anomaly contour")
sgtitle(sprintf("%s | score %.4f | threshold %.4f | %s | %.1f ms", ...
    model.category, score, model.scoreThreshold, ternary(isAnomaly,"ANOMALY","NORMAL"), elapsedMs));

result = struct("category",model.category,"score",score,"threshold",model.scoreThreshold, ...
    "decision",ternary(isAnomaly,"ANOMALY","NORMAL"),"inferenceMs",elapsedMs, ...
    "map",map,"mask",mask,"contour",boundary);
end

function out = ternary(condition, yes, no)
if condition, out = yes; else, out = no; end
end
