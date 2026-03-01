import torch 
import torch .nn as nn 
import pandas as pd 
import numpy as np 
from sklearn .preprocessing import StandardScaler 
from sklearn .model_selection import train_test_split 
from torch .utils .data import Dataset ,DataLoader 
import matplotlib .pyplot as plt 
import time 
from torch .optim .lr_scheduler import ReduceLROnPlateau 

# Dataset wrapper for tabular features and optional targets.
class TimeSeriesDataset (Dataset ):
    def __init__ (self ,features ,targets =None ):
        self .features =features 
        self .targets =targets 

    def __len__ (self ):
        return len (self .features )

    def __getitem__ (self ,idx ):
        if self .targets is not None :
            return self .features [idx ],self .targets [idx ]
        return self .features [idx ]

# Feed-forward regression model for tabular inputs.
class PredictionModel (nn .Module ):
    def __init__ (self ,input_size ):
        super (PredictionModel ,self ).__init__ ()
        self .layers =nn .Sequential (
        nn .Linear (input_size ,256 ),
        nn .BatchNorm1d (256 ),
        nn .ReLU (),
        nn .Dropout (0.3 ),
        nn .Linear (256 ,128 ),
        nn .BatchNorm1d (128 ),
        nn .ReLU (),
        nn .Dropout (0.3 ),
        nn .Linear (128 ,64 ),
        nn .BatchNorm1d (64 ),
        nn .ReLU (),
        nn .Dropout (0.2 ),
        nn .Linear (64 ,32 ),
        nn .BatchNorm1d (32 ),
        nn .ReLU (),
        nn .Linear (32 ,1 )
        )

    def forward (self ,x ):
        return self .layers (x )

# Load and scale training/evaluation data from Excel files.
def preprocess_data (train_path ,eval_path ):
    # Read the raw Excel files into DataFrames.
    train_data =pd .read_excel (train_path )
    eval_data =pd .read_excel (eval_path )

    # Split features and target column.
    X_train =train_data .drop ('Y',axis =1 ).values 
    y_train =train_data ['Y'].values 
    X_eval =eval_data .drop ('Y',axis =1 ).values 

    # Standardize features based on training data.
    scaler =StandardScaler ()
    X_train_scaled =scaler .fit_transform (X_train )
    X_eval_scaled =scaler .transform (X_eval )

    return X_train_scaled ,y_train ,X_eval_scaled ,scaler 

# Mean absolute error helper.
def calculate_mae (y_true ,y_pred ):
    return np .mean (np .abs (y_true -y_pred ))

def train_model (model ,train_loader ,val_loader ,criterion ,optimizer ,scheduler ,device ,num_epochs ,patience =10 ):
    model .train ()
    train_losses =[]
    val_losses =[]
    best_val_mae =float ('inf')
    no_improve_epochs =0 

    # Enable cuDNN autotuner for faster training on fixed input sizes.
    torch .backends .cudnn .benchmark =True 

    for epoch in range (num_epochs ):
        # Training pass.
        model .train ()
        train_loss =0 
        start_time =time .time ()

        for batch_x ,batch_y in train_loader :
            batch_x ,batch_y =batch_x .to (device ),batch_y .to (device )

            optimizer .zero_grad ()
            outputs =model (batch_x )
            loss =criterion (outputs ,batch_y .unsqueeze (1 ))
            loss .backward ()
            optimizer .step ()

            train_loss +=loss .item ()

        avg_train_loss =train_loss /len (train_loader )
        train_losses .append (avg_train_loss )

        # Validation pass.
        model .eval ()
        val_loss =0 
        all_preds =[]
        all_targets =[]

        with torch .no_grad ():
            for batch_x ,batch_y in val_loader :
                batch_x ,batch_y =batch_x .to (device ),batch_y .to (device )
                outputs =model (batch_x )
                loss =criterion (outputs ,batch_y .unsqueeze (1 ))
                val_loss +=loss .item ()

                all_preds .extend (outputs .cpu ().numpy ())
                all_targets .extend (batch_y .cpu ().numpy ())

        avg_val_loss =val_loss /len (val_loader )
        val_losses .append (avg_val_loss )

        # Compute validation MAE for scheduling and early stopping.
        val_mae =calculate_mae (np .array (all_targets ),np .array (all_preds ).flatten ())

        # Adjust learning rate based on validation MAE.
        scheduler .step (val_mae )

        epoch_time =time .time ()-start_time 

        if (epoch +1 )%5 ==0 :
            print (f'Epoch [{epoch +1 }/{num_epochs }], '
            f'Train Loss: {avg_train_loss :.4f}, '
            f'Val Loss: {avg_val_loss :.4f}, '
            f'Val MAE: {val_mae :.4f}, '
            f'LR: {optimizer .param_groups [0 ]["lr"]:.6f}, '
            f'Time: {epoch_time :.2f}s')

        # Track the best model checkpoint.
        if val_mae <best_val_mae :
            best_val_mae =val_mae 
            torch .save (model .state_dict (),'best_model.pth')
            no_improve_epochs =0 
        else :
            no_improve_epochs +=1 

        # Stop if validation does not improve for several epochs.
        if no_improve_epochs >=patience :
            print (f'Early stopping triggered after {epoch +1 } epochs')
            break 

    return train_losses ,val_losses ,best_val_mae 

# Run inference on the evaluation set.
def predict (model ,eval_loader ,device ):
    model .eval ()
    predictions =[]

    with torch .no_grad ():
        for batch_x in eval_loader :
            batch_x =batch_x .to (device )
            outputs =model (batch_x )
            predictions .extend (outputs .cpu ().numpy ())

    return np .array (predictions ).flatten ()

def main ():
    # Seed for reproducible splits and initialization.
    torch .manual_seed (42 )
    if torch .cuda .is_available ():
        torch .cuda .manual_seed (42 )

    # Pick the best available device.
    device =torch .device ('cuda'if torch .cuda .is_available ()else 'cpu')
    print (f'Using device: {device }')
    if torch .cuda .is_available ():
        print (f'GPU: {torch .cuda .get_device_name (0 )}')

    # Load training and evaluation datasets.
    train_data =pd .read_excel ("2.1 training data.xlsx")
    eval_data =pd .read_excel ("2.2 evaluating data for students.xlsx")

    # Split into training/validation sets.
    X =train_data .drop ('Y',axis =1 ).values 
    y =train_data ['Y'].values 
    X_train ,X_val ,y_train ,y_val =train_test_split (X ,y ,test_size =0.2 ,random_state =42 )

    # Scale features with statistics from the training split.
    scaler =StandardScaler ()
    X_train_scaled =scaler .fit_transform (X_train )
    X_val_scaled =scaler .transform (X_val )
    X_eval_scaled =scaler .transform (eval_data .drop ('Y',axis =1 ).values )

    # Wrap arrays in Dataset / DataLoader helpers.
    train_dataset =TimeSeriesDataset (
    torch .FloatTensor (X_train_scaled ),
    torch .FloatTensor (y_train )
    )
    val_dataset =TimeSeriesDataset (
    torch .FloatTensor (X_val_scaled ),
    torch .FloatTensor (y_val )
    )
    eval_dataset =TimeSeriesDataset (torch .FloatTensor (X_eval_scaled ))

    train_loader =DataLoader (
    train_dataset ,
    batch_size =128 ,
    shuffle =True ,
    num_workers =4 ,
    pin_memory =True 
    )
    val_loader =DataLoader (
    val_dataset ,
    batch_size =128 ,
    shuffle =False ,
    num_workers =4 ,
    pin_memory =True 
    )
    eval_loader =DataLoader (
    eval_dataset ,
    batch_size =128 ,
    shuffle =False ,
    num_workers =4 ,
    pin_memory =True 
    )

    # Create model, loss, optimizer, and LR scheduler.
    model =PredictionModel (input_size =X_train .shape [1 ]).to (device )
    criterion =nn .MSELoss ()
    optimizer =torch .optim .Adam (model .parameters (),lr =0.001 ,weight_decay =1e-5 )
    scheduler =ReduceLROnPlateau (optimizer ,mode ='min',factor =0.5 ,patience =5 )

    # Train the model.
    print ("Starting training...")
    start_time =time .time ()
    train_losses ,val_losses ,best_val_mae =train_model (
    model ,train_loader ,val_loader ,criterion ,optimizer ,scheduler ,
    device ,num_epochs =200 ,patience =15 
    )
    total_time =time .time ()-start_time 
    print (f"Training completed in {total_time :.2f}s")
    print (f"Best validation MAE: {best_val_mae :.4f}")

    # Load the best checkpoint before evaluation.
    model .load_state_dict (torch .load ('best_model.pth'))

    # Save training/validation loss curves.
    plt .figure (figsize =(10 ,5 ))
    plt .plot (train_losses ,label ='Training Loss')
    plt .plot (val_losses ,label ='Validation Loss')
    plt .title ('Training and Validation Loss')
    plt .xlabel ('Epoch')
    plt .ylabel ('Loss')
    plt .legend ()
    plt .savefig ('training_validation_loss.png')
    plt .close ()

    # Generate predictions for the evaluation dataset.
    print ("Generating evaluation predictions...")
    predictions =predict (model ,eval_loader ,device )

    # Write predictions back to an Excel file.
    eval_data ['Y']=predictions 
    eval_data .to_excel ('prediction_results.xlsx',index =False )

    print ("Saved predictions to prediction_results.xlsx")

if __name__ =="__main__":
    main ()
