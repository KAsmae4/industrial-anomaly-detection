function modern_open_visual_app(projectRoot, category)
% Launch the R2026b Visual Anomaly Detector with MVTec partitions preloaded.
arguments
    projectRoot (1,1) string
    category (1,1) string {mustBeMember(category,["bottle","metal_nut","carpet","grid","leather","tile"])}
end
modern_check_environment();
root = fullfile(projectRoot, "data", category);
trainDS = imageDatastore(fullfile(root,"train"), IncludeSubfolders=true, LabelSource="foldernames");
testDS = imageDatastore(fullfile(root,"test"), IncludeSubfolders=true, LabelSource="foldernames");

% The app needs a separate calibration datastore. Only normal train images
% are passed here, preserving the project's normal-only protocol.
good = imageDatastore(fullfile(root,"train","good"), LabelSource="foldernames");
[trainGood, calGood] = splitEachLabel(good, 0.80, "randomized");
visualAnomalyDetector(trainGood, calGood, testDS, setdiff(categories(testDS.Labels), "good"));
end
