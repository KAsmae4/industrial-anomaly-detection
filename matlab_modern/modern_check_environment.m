function modern_check_environment()
% Verify the MATLAB Online products required for the native modern workflow.
required = ["Deep Learning Toolbox", "Image Processing Toolbox"];
installed = string({ver.Name});
missing = required(~ismember(required, installed));
if ~isempty(missing)
    error("Project15:MissingToolbox", "Missing toolbox: %s", join(missing, ", "));
end
if exist("patchCoreAnomalyDetector", "file") ~= 2
    error("Project15:PatchCoreUnavailable", ...
        ["patchCoreAnomalyDetector is unavailable. Use MATLAB R2026b with " ...
         "Visual Inspection Toolbox, or an earlier supported release with " ...
         "Automated Visual Inspection Library installed from Add-On Explorer."]);
end
if exist("resnet18", "file") ~= 2
    error("Project15:ResNetUnavailable", ...
        "Install Deep Learning Toolbox Model for ResNet-18 Network from Add-On Explorer.");
end
fprintf("Modern MATLAB anomaly-detection environment is ready.\n");
end
