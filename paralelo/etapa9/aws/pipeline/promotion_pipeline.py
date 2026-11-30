import boto3
from sagemaker import image_uris
from sagemaker.model import Model
from sagemaker.processing import FrameworkProcessor, ProcessingInput, ProcessingOutput
from sagemaker.pytorch.estimator import PyTorch
from sagemaker.transformer import Transformer
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.execution_variables import ExecutionVariables
from sagemaker.workflow.fail_step import FailStep
from sagemaker.workflow.functions import Join, JsonGet
from sagemaker.workflow.model_step import ModelStep
from sagemaker.workflow.parameters import ParameterFloat, ParameterString
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.steps import ProcessingStep, TransformStep

BUCKET = "force2020-litofacies-637423617828"
FRAMEWORK, PY = "2.3", "py311"


def build_pipeline(*, role_arn, code_prefix, promotion_code_version, model_uri, custodio_uri, curated_uri, gates,
                   region="us-east-1", name="force2020-promotion-pipeline", group="force2020-litofacies"):
    session = PipelineSession(boto_session=boto3.Session(region_name=region), default_bucket=BUCKET)
    model_artifact = ParameterString("ModelArtifactUri", default_value=model_uri)
    custodio = ParameterString("CustodioUri", default_value=custodio_uri)
    curated = ParameterString("CuratedUri", default_value=curated_uri)
    gate_logistic = ParameterFloat("GateLogistic", default_value=gates["logistica"])
    gate_constant = ParameterFloat("GateConstant", default_value=gates["constante"])
    output_root = f"s3://{BUCKET}/ml-pipelines/force2020"
    exec_id = ExecutionVariables.PIPELINE_EXECUTION_ID

    processor = FrameworkProcessor(estimator_cls=PyTorch, framework_version=FRAMEWORK, py_version=PY, role=role_arn,
                                   instance_count=1, instance_type="ml.m5.large", base_job_name="force2020-promotion",
                                   sagemaker_session=session)
    source = f"{code_prefix}/sourcedir.tar.gz"
    out = lambda n, sub: ProcessingOutput(output_name=n, source=f"/opt/ml/processing/output{sub}",
                                          destination=Join(on="/", values=[output_root, n, exec_id]))
    inp = lambda src, n: ProcessingInput(source=src, destination=f"/opt/ml/processing/input/{n}", input_name=n)

    report = PropertyFile(name="ArtifactValidation", output_name="artifact_validation", path="artifact_validation.json")
    reevaluate = ProcessingStep(
        name="ReevaluateModelArtifact",
        step_args=processor.run(code="reevaluate.py", source_dir=source,
                                inputs=[inp(model_artifact, "model"), inp(custodio, "custodio"), inp(curated, "curated")],
                                outputs=[out("artifact_validation", "")],
                                arguments=["--gate-logistic", gate_logistic.to_string(), "--gate-constant", gate_constant.to_string()]),
        property_files=[report])
    contract_uri = reevaluate.properties.ProcessingOutputConfig.Outputs["artifact_validation"].S3Output.S3Uri

    prepare = ProcessingStep(
        name="PrepareScoringDataset",
        step_args=processor.run(code="prepare_scoring.py", source_dir=source,
                                inputs=[inp(custodio, "custodio"), inp(curated, "curated")],
                                outputs=[out("prepared", "/data"), out("manifest", "/manifest")], arguments=["--set", "test"]),
        depends_on=[reevaluate])
    prepared_uri = prepare.properties.ProcessingOutputConfig.Outputs["prepared"].S3Output.S3Uri
    manifest_uri = prepare.properties.ProcessingOutputConfig.Outputs["manifest"].S3Output.S3Uri

    image = image_uris.retrieve("pytorch", region, version=FRAMEWORK, py_version=PY, instance_type="ml.m5.large", image_scope="inference")
    # el codigo de inferencia viaja dentro de model.tar.gz (code/): no hace falta reempaquetar
    candidate = Model(image_uri=image, model_data=model_artifact, role=role_arn, sagemaker_session=session,
                      env={"SAGEMAKER_PROGRAM": "inference.py", "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code"})
    create = ModelStep(name="CreateCandidateBatchModel", step_args=candidate.create(instance_type="ml.m5.large"), depends_on=[prepare])
    raw_out = Join(on="/", values=[output_root, "raw-transform", exec_id])
    transformer = Transformer(model_name=create.properties.ModelName, instance_count=1, instance_type="ml.m5.large",
                              output_path=raw_out, accept="application/x-parquet", strategy="SingleRecord",
                              max_payload=100, max_concurrent_transforms=1, sagemaker_session=session)
    transform = TransformStep(name="BatchScoreTestWells",
                              step_args=transformer.transform(data=prepared_uri, content_type="application/x-parquet", split_type=None))

    validate = ProcessingStep(
        name="ValidatePredictionsProvisionally",
        step_args=processor.run(code="validate_predictions.py", source_dir=source,
                                inputs=[inp(raw_out, "predictions"), inp(manifest_uri, "manifest"), inp(custodio, "custodio")],
                                outputs=[out("validated", "")]),
        depends_on=[transform])
    validated_uri = validate.properties.ProcessingOutputConfig.Outputs["validated"].S3Output.S3Uri

    register = ProcessingStep(
        name="RegisterPendingModelIdempotently",
        step_args=processor.run(code="register_model.py", source_dir=source, inputs=[inp(contract_uri, "contract")],
                                outputs=[out("registration", "")],
                                arguments=["register", "--region", region, "--candidate-model-name", create.properties.ModelName,
                                           "--model-package-group", group,
                                           "--evaluation-uri", Join(on="/", values=[contract_uri, "evaluation.json"]),
                                           "--promotion-code-version", promotion_code_version, "--pipeline-execution-id", exec_id]),
        depends_on=[validate])
    registration_uri = register.properties.ProcessingOutputConfig.Outputs["registration"].S3Output.S3Uri

    published = Join(on="/", values=[f"s3://{BUCKET}/predictions/force2020", "environment=staging", "conjunto=prueba",
                                     Join(on="=", values=["run_id", exec_id])])
    publish = ProcessingStep(
        name="PublishPredictions",
        step_args=processor.run(code="publish_predictions.py", source_dir=source,
                                inputs=[inp(validated_uri, "validated"), inp(registration_uri, "registration")],
                                outputs=[ProcessingOutput(output_name="published", source="/opt/ml/processing/output", destination=published)]),
        depends_on=[register])
    approve = ProcessingStep(
        name="ApproveRegisteredModel",
        step_args=processor.run(code="register_model.py", source_dir=source, inputs=[inp(registration_uri, "registration")],
                                outputs=[out("approval", "")], arguments=["approve", "--region", region]),
        depends_on=[publish])

    gate = ConditionStep(
        name="CheckModelQualityGate",
        conditions=[
            ConditionGreaterThanOrEqualTo(left=JsonGet(step_name=reevaluate.name, property_file=report, json_path="score_pozo_pliegue0"), right=gate_logistic),
            ConditionGreaterThanOrEqualTo(left=JsonGet(step_name=reevaluate.name, property_file=report, json_path="score_pozo_pliegue0"), right=gate_constant),
        ],
        if_steps=[prepare, create, transform, validate, register, publish, approve],
        else_steps=[FailStep(name="RejectModelArtifact", error_message="cnn_s0 no supera a la logistica o al constante en el pliegue 0")])
    return Pipeline(name=name, parameters=[model_artifact, custodio, curated, gate_logistic, gate_constant],
                    steps=[reevaluate, gate], sagemaker_session=session)
