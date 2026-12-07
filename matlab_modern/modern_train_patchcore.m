function modelFile = modern_train_patchcore(projectRoot, category, compressionRatio)
% Train a native MATLAB PatchCore detector from normal images only.
% Calibration uses only held-out normal images and never test labels.
arguments
    projectRoot (1,1) string
    category (1,1) string {mustBeMember(category,["bottle","metal_nut","carpet","grid","leather","tile"])}
    compressionRatio (1,1) double {mustBeGreaterThan(compressionRatio,0),mustBeLessThanOrEqual(compressionRatio,1)} = 0.10
end

modern_check_environment();
goodFolder = fullfile(projectRoot, "data", category, "train", "good");
assert(isfolder(goodFolder), "Normal training folder not found: %s", goodFolder);
allNormal = imageDatastore(goodFolder, IncludeSubfolders=true, LabelSource="foldernames");
assert(numel(allNormal.Files) >= 10, "At least ten normal images are required.");

% Fixed seed makes the training/calibration split reproducible.
rng(42, "twister");
[fitDS, calDS] = splitEachLabel(allNormal, 0.80, "randomized");
resizeFcn = @(I) imresize(im2uint8(I), [256 256]);
fitDS = transform(fitDS, resizeFcn);
calDS = transform(calDS, resizeFcn);

detectorIn = patchCoreAnomalyDetector(Backbone="resnet18");
detector = trainPatchCoreAnomalyDetector(fitDS, detectorIn, ...
    CompressionRatio=compressionRatio, SubsamplingStrategy="greedycoreset");

% q99 normal-only score threshold: valid without anomalous calibration images.
scores = predict(detector, calDS);
detector.Threshold = prctile(scores, 99);

% A fixed map scale and pixel display threshold make maps comparable.
reset(calDS);
mapValues = [];
while hasdata(calDS)
    I = read(calDS);
    M = double(anomalyMap(detector, I));
    mapValues = [mapValues; M(:)]; %#ok<AGROW>
end
model.category = category;
model.compressionRatio = compressionRatio;
model.detector = detector;
model.scoreThreshold = detector.Threshold;
model.mapDisplayMax = prctile(mapValues, 99.5);
model.mapMaskThreshold = prctile(mapValues, 99.0);
model.seed = 42;
model.protocol = "train/good only, 80/20 normal calibration, q99 normal threshold";

out = fullfile(projectRoot, "matlab_modern", "models");
if ~isfolder(out), mkdir(out); end
modelFile = fullfile(out, category + "_patchcore_" + string(compressionRatio) + ".mat");
save(modelFile, "model", "-v7.3");
fprintf("Saved native MATLAB PatchCore model: %s\n", modelFile);
end
