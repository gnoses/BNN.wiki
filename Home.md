# Boosted NN


	function run_train()

	clc; clear; close all;


	addpath '../common';
	addpath(genpath('../common/minFunc_2012/minFunc'));

	% [data_train, labels_train, data_test, labels_test] = load_preprocess_mnist();
	load trainData


	% basic neural network parameter
	bnnModel.NNParam = [];
	bnnModel.NNParam.input_dim = 784;
	bnnModel.NNParam.output_dim = 10;
	bnnModel.NNParam.layer_sizes = [32, bnnModel.NNParam.output_dim];
	bnnModel.NNParam.lambda = 0;

	bnnModel.NNParam.activation_fun = 'tanh';
	bnnModel.NNParam.verboseTraining = false;
	bnnModel.NNParam.useGPU = true;

	% Boosted NN parameter (common, not changed further)
	bnnModel.fullFeatureSize = size(data_train,2);
	bnnModel.sampledFeatureSize = bnnModel.fullFeatureSize / 2;
	bnnModel.NNParam.input_dim = bnnModel.sampledFeatureSize;

	if (1)
		tic()    
		nnWeight = TrainNNFull(bnnModel.NNParam, data_train, labels_train);
		fullTrainingTime = toc();
		save ('fullOptTheta', 'nnWeight', 'fullTrainingTime');    
	else
		load fullOptTheta;
	end

	[acc_train, acc_test] = TestFullNN(nnWeight,bnnModel.NNParam, data_train, labels_train, data_test, labels_test);

	fprintf('Full MLP train: %f, test: %f ( %f min)\n', acc_train, acc_test, fullTrainingTime/60);

	% save ()
	bnnModelList = {};

	for t=1:10
		bnnModel.trees = 5+(3*t);
		
	%     m = 5000;
		
	%     tic()
		for j=1:10
			bnnModel.batchRatio = 1.0 - (j / 10);
			bnnModel.batchSize = size(data_train,1) * (1 - bnnModel.batchRatio);
			hiddenSizeList = [784 512 256 128 64 32];
			for k=1:size(hiddenSizeList,2)
				bnnModel.NNParam.layer_sizes = [hiddenSizeList(k), bnnModel.NNParam.output_dim ];
				tic();
				bnnModel = TrainBoostedNN(bnnModel, data_train,labels_train,data_test, labels_test);
				elapsedTime = toc();
			
				[bnnModel.acc_train, bnnModel.acc_test] = TestBoostedNN(bnnModel, data_train, labels_train, data_test, labels_test);
				
				bnnModelList{end+1} = bnnModel;
				
				fprintf('trees:%.0f,batch:%.0f,hidden:%.0f,train:%f,test:%f ( %f min)\n', ...
					round(bnnModel.trees), (round(bnnModel.batchSize(1))),round(bnnModel.NNParam.layer_sizes(1)) , bnnModel.acc_train, bnnModel.acc_test, elapsedTime/60);
			end
		end    
	end

	save ('bnnModel', 'bnnModelList');

	end